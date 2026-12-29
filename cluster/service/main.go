// Testbed service: a shop front end backed by PostgreSQL through a bounded
// connection pool. Interventions are switched at run time through /config.
package main

import (
	"bufio"
	"bytes"
	"crypto/hmac"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	mrand "math/rand"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// minimal PostgreSQL simple-query client with SCRAM-SHA-256 authentication
type PG struct {
	c net.Conn
	r *bufio.Reader
}

func dial(addr string) (*PG, error) {
	c, e := net.Dial("tcp", addr)
	if e != nil {
		return nil, e
	}
	p := &PG{c, bufio.NewReader(c)}
	b := []byte{0, 0, 0, 0, 0, 3, 0, 0}
	b = append(b, "user\x00shop\x00database\x00shop\x00\x00"...)
	binary.BigEndian.PutUint32(b, uint32(len(b)))
	if _, e = c.Write(b); e != nil {
		return nil, e
	}
	if e = p.login(os.Getenv("DB_PASSWORD")); e != nil {
		return nil, e
	}
	return p, p.wait()
}
func (p *PG) read() (byte, []byte, error) {
	var h [5]byte
	if _, e := io.ReadFull(p.r, h[:]); e != nil {
		return 0, nil, e
	}
	b := make([]byte, binary.BigEndian.Uint32(h[1:])-4)
	_, e := io.ReadFull(p.r, b)
	if e == nil && h[0] == 'E' {
		e = fmt.Errorf("%q", b)
	}
	return h[0], b, e
}
func (p *PG) send(b []byte) error {
	m := append([]byte{'p', 0, 0, 0, 0}, b...)
	binary.BigEndian.PutUint32(m[1:], uint32(len(b)+4))
	_, e := p.c.Write(m)
	return e
}
func mac(k []byte, m string) []byte {
	h := hmac.New(sha256.New, k)
	h.Write([]byte(m))
	return h.Sum(nil)
}
func (p *PG) login(password string) error { // RFC 5802 without channel binding
	t, b, e := p.read()
	if e != nil {
		return e
	}
	if t != 'R' || len(b) < 4 || binary.BigEndian.Uint32(b) != 10 || !bytes.Contains(b, []byte("SCRAM-SHA-256")) {
		return fmt.Errorf("server did not ask for SCRAM-SHA-256")
	}
	n := make([]byte, 18)
	rand.Read(n)
	first := "n=,r=" + base64.StdEncoding.EncodeToString(n)
	m := append([]byte("SCRAM-SHA-256\x00"), 0, 0, 0, 0)
	binary.BigEndian.PutUint32(m[14:], uint32(len(first)+3))
	if e = p.send(append(m, "n,,"+first...)); e != nil {
		return e
	}
	if _, b, e = p.read(); e != nil {
		return e
	}
	srv := string(b[4:])
	var nonce, salt string
	var iter int
	for _, f := range strings.Split(srv, ",") {
		switch {
		case strings.HasPrefix(f, "r="):
			nonce = f[2:]
		case strings.HasPrefix(f, "s="):
			salt = f[2:]
		case strings.HasPrefix(f, "i="):
			fmt.Sscan(f[2:], &iter)
		}
	}
	if !strings.HasPrefix(nonce, first[5:]) || iter < 1 {
		return fmt.Errorf("bad server nonce")
	}
	sl, _ := base64.StdEncoding.DecodeString(salt)
	key, e := pbkdf2.Key(sha256.New, password, sl, iter, 32)
	if e != nil {
		return e
	}
	ck := mac(key, "Client Key")
	sk := sha256.Sum256(ck)
	last := "c=biws,r=" + nonce
	auth := first + "," + srv + "," + last
	sig := mac(sk[:], auth)
	for i := range ck {
		ck[i] ^= sig[i]
	}
	if e = p.send([]byte(last + ",p=" + base64.StdEncoding.EncodeToString(ck))); e != nil {
		return e
	}
	if _, b, e = p.read(); e != nil {
		return e
	}
	if want := "v=" + base64.StdEncoding.EncodeToString(mac(mac(key, "Server Key"), auth)); string(b[4:]) != want {
		return fmt.Errorf("bad server signature")
	}
	return nil
}
func (p *PG) wait() error { // read messages until ReadyForQuery
	var h [5]byte
	var err error
	for {
		if _, e := io.ReadFull(p.r, h[:]); e != nil {
			return e
		}
		b := make([]byte, binary.BigEndian.Uint32(h[1:])-4)
		if _, e := io.ReadFull(p.r, b); e != nil {
			return e
		}
		if h[0] == 'E' {
			err = fmt.Errorf("%q", b)
		}
		if h[0] == 'Z' {
			return err
		}
	}
}
func (p *PG) Exec(q string) error {
	b := make([]byte, 5, len(q)+6)
	b[0] = 'Q'
	b = append(b, q...)
	b = append(b, 0)
	binary.BigEndian.PutUint32(b[1:], uint32(len(b)-1))
	if _, e := p.c.Write(b); e != nil {
		return e
	}
	return p.wait()
}

const PoolSize = 10

var pool = make(chan *PG, PoolSize)

type Cfg struct {
	Rows    int     // rows scanned by the product query (CPU work)
	RecRows int     // extra rows when recommendations are on
	HoldMs  float64 // time a connection is held for a downstream call
	RecHold float64 // extra hold when recommendations are on
	Rec     bool    // recommendations on
	Limit   float64 // admitted requests/s, 0 = no limit
	Batch   int     // connections occupied by the batch job
}

var cfg atomic.Pointer[Cfg]
var tokens float64
var last time.Time
var mu sync.Mutex
var inuseNs, done, shed int64

func admit(l float64) bool {
	if l <= 0 {
		return true
	}
	mu.Lock()
	defer mu.Unlock()
	n := time.Now()
	tokens += n.Sub(last).Seconds() * l
	last = n
	if tokens > l*0.2 {
		tokens = l * 0.2
	}
	if tokens < 1 {
		return false
	}
	tokens--
	return true
}

func main() {
	cfg.Store(&Cfg{Rows: 100})
	for n := 0; n < PoolSize; {
		if p, e := dial(os.Getenv("DB")); e == nil {
			pool <- p
			n++
		} else {
			time.Sleep(500 * time.Millisecond)
		}
	}
	for b := 0; b < 6; b++ { // batch workers: long transactions that hold a pooled connection
		go func(b int) {
			for {
				if cfg.Load().Batch <= b {
					time.Sleep(20 * time.Millisecond)
					continue
				}
				c := <-pool
				t := time.Now()
				c.Exec("SELECT pg_sleep(0.4)")
				atomic.AddInt64(&inuseNs, int64(time.Since(t)))
				pool <- c
			}
		}(b)
	}
	http.HandleFunc("/buy", func(w http.ResponseWriter, r *http.Request) {
		c := cfg.Load()
		if !admit(c.Limit) {
			atomic.AddInt64(&shed, 1)
			w.WriteHeader(429)
			return
		}
		conn := <-pool // abandoned requests keep their place in the queue
		t := time.Now()
		var e error
		if c.Rows > 0 {
			a := mrand.Intn(2000)
			e = conn.Exec(fmt.Sprintf("SELECT %s(price*length(descr)) FROM products WHERE id BETWEEN %d AND %d", "sum", a, a+c.Rows))
		}
		if c.Rec && c.RecRows > 0 {
			a := mrand.Intn(2000)
			e = conn.Exec(fmt.Sprintf("SELECT %s(price*length(descr)) FROM products WHERE id BETWEEN %d AND %d", "max", a, a+c.RecRows))
		}
		h := c.HoldMs
		if c.Rec {
			h += c.RecHold
		}
		if h > 0 {
			e = conn.Exec(fmt.Sprintf("SELECT pg_sleep(%f)", h/1000))
		}
		atomic.AddInt64(&inuseNs, int64(time.Since(t)))
		pool <- conn
		atomic.AddInt64(&done, 1)
		if e != nil {
			w.WriteHeader(500)
			return
		}
		w.Write([]byte("ok"))
	})
	http.HandleFunc("/config", func(w http.ResponseWriter, r *http.Request) {
		n := &Cfg{}
		if json.NewDecoder(r.Body).Decode(n) != nil {
			w.WriteHeader(400)
			return
		}
		mu.Lock()
		tokens = 0
		last = time.Now()
		mu.Unlock()
		cfg.Store(n)
	})
	http.HandleFunc("/stats", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]int64{"inuse_ns": atomic.LoadInt64(&inuseNs), "done": atomic.LoadInt64(&done), "shed": atomic.LoadInt64(&shed), "acquired": int64(PoolSize - len(pool))})
	})
	panic(http.ListenAndServe(":8080", nil))
}
