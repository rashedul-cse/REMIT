// Open-loop load driver. Reads jobs (JSON lines) for one stack, writes one result per run.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type Cfg struct {
	Rows, RecRows   int
	HoldMs, RecHold float64
	Rec             bool
	Limit           float64
	Batch           int
}
type Job struct {
	Id, App, Conf, W, Rep int
	Rate, Spike           float64
	Off, On               Cfg // configuration with everything retained, and with W withdrawn
	Retries               int
	Warm, Dur, Probe      int
	Seed                  int64
}
type Stats struct {
	Inuse                int64 `json:"inuse_ns"`
	Done, Shed, Acquired int64
}

var cl = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 2000, MaxConnsPerHost: 0, Proxy: nil}}

func main() {
	base, cg := os.Args[1], os.Args[2]
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	out := json.NewEncoder(os.Stdout)
	for sc.Scan() {
		var j Job
		if json.Unmarshal(sc.Bytes(), &j) == nil {
			out.Encode(run(base, cg, j))
		}
	}
}
func set(b string, c Cfg) {
	d, _ := json.Marshal(c)
	r, e := cl.Post(b+"/config", "application/json", bytes.NewReader(d))
	if e == nil {
		io.Copy(io.Discard, r.Body)
		r.Body.Close()
	}
}
func stats(b string) (s Stats) {
	r, e := cl.Get(b + "/stats")
	if e == nil {
		json.NewDecoder(r.Body).Decode(&s)
		r.Body.Close()
	}
	return
}
func cpu(p string) float64 {
	d, _ := os.ReadFile(p + "/cpuacct.usage")
	v, _ := strconv.ParseFloat(strings.TrimSpace(string(d)), 64)
	return v / 1e9
}
func attempt(b string) (int, time.Duration) {
	ctx, c := context.WithTimeout(context.Background(), time.Second)
	defer c()
	t := time.Now()
	q, _ := http.NewRequestWithContext(ctx, "GET", b+"/buy", nil)
	r, e := cl.Do(q)
	if e != nil {
		return 0, time.Since(t)
	}
	io.Copy(io.Discard, r.Body)
	r.Body.Close()
	return r.StatusCode, time.Since(t)
}
func run(b, cg string, j Job) map[string]any {
	rng := rand.New(rand.NewSource(j.Seed))
	set(b, Cfg{Rows: j.Off.Rows, HoldMs: j.Off.HoldMs})
	for k, z := 0, 0; k < 200 && z < 5; k++ {
		if stats(b).Acquired == 0 {
			z++
		} else {
			z = 0
		}
		time.Sleep(100 * time.Millisecond)
	}
	set(b, j.Off)
	n := j.Warm + j.Dur
	lat := make([][]float64, n)
	var mu sync.Mutex
	var wg sync.WaitGroup
	t0 := time.Now()
	ap := t0.Add(time.Duration(j.Warm) * time.Second)
	applied := false
	var s0, s1 Stats
	var c0, c1 float64
	probed := false
	next := t0
	for {
		now := time.Now()
		el := now.Sub(t0).Seconds()
		if el >= float64(n) {
			break
		}
		if !applied && now.After(ap) {
			set(b, j.On)
			applied = true
			s0 = stats(b)
			c0 = cpu(cg)
		}
		if applied && !probed && el >= float64(j.Warm+j.Probe) {
			s1 = stats(b)
			c1 = cpu(cg)
			probed = true
		}
		if now.Before(next) {
			time.Sleep(next.Sub(now))
			continue
		}
		sec := int(next.Sub(t0).Seconds())
		rate := j.Rate
		since := sec - j.Warm
		if since >= 10 && since < 13 {
			rate *= 1 + j.Spike
		}
		retr := 0
		if applied {
			retr = j.Retries
		}
		if sec < n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				st := time.Now()
				code := 0
				for a := 0; a <= retr; a++ {
					code, _ = attempt(b)
					if code != 0 {
						break
					}
					time.Sleep(50 * time.Millisecond)
				}
				if code == 429 {
					return
				}
				l := time.Since(st).Seconds()
				if code == 0 {
					l = 9
				}
				mu.Lock()
				lat[sec] = append(lat[sec], l)
				mu.Unlock()
			}()
		}
		next = next.Add(time.Duration(-math.Log(1-rng.Float64()) / rate * 1e9))
	}
	wg.Wait()
	med := make([]float64, n)
	run_, best, slow, al := 0, 0, 0, 0
	for i := range lat {
		v := lat[i]
		sort.Float64s(v)
		if len(v) > 0 {
			med[i] = math.Round(1000*v[len(v)/2]) / 1000
		}
		if i >= j.Warm {
			if med[i] > 1 {
				run_++
				if run_ > best {
					best = run_
				}
			} else {
				run_ = 0
			}
			if i < j.Warm+j.Probe && med[i] > 0.5 {
				slow++
				al = 1
			}
		}
	}
	return map[string]any{"id": j.Id, "app": j.App, "conf": j.Conf, "w": j.W, "rep": j.Rep, "longest": best, "alarm": al, "slow": slow,
		"cpu": (c1 - c0) / float64(j.Probe), "pool": float64(s1.Inuse-s0.Inuse) / 1e9 / float64(j.Probe) / 10, "done": float64(s1.Done-s0.Done) / float64(j.Probe), "med": med}
}
