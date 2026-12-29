// Episode driver for one stack. Keeps an open-loop load running for a whole episode while a
// controller on standard input switches interventions and asks for guarded probe windows.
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
	"sync/atomic"
	"time"
)

type Cfg struct {
	Rows, RecRows   int
	HoldMs, RecHold float64
	Rec             bool
	Limit           float64
	Batch           int
}
type Cmd struct {
	Cmd string
	// begin
	Rate, Spike          float64
	SpikeAt, Total, Warm int
	Seed                 int64
	Off                  Cfg
	OffRetries           int
	// phase: apply Cfg for Dur seconds; Guard restores Off when the alarm sounds
	Cfg          Cfg
	Retries, Dur int
	Guard        bool
	Last         bool // Last: the episode ends with this phase, spike in its middle
	Hold         bool // Hold: stay in this phase for one more second, so that its last second can be judged before the answer
}
type Stats struct {
	Inuse                int64 `json:"inuse_ns"`
	Done, Shed, Acquired int64
}

var cl = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 2000, Proxy: nil}}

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
func attempt(b string) int {
	ctx, c := context.WithTimeout(context.Background(), time.Second)
	defer c()
	q, _ := http.NewRequestWithContext(ctx, "GET", b+"/buy", nil)
	r, e := cl.Do(q)
	if e != nil {
		return 0
	}
	io.Copy(io.Discard, r.Body)
	r.Body.Close()
	return r.StatusCode
}
func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	sort.Float64s(v)
	return v[len(v)/2]
}

func main() {
	b, cg := os.Args[1], os.Args[2]
	sc := bufio.NewScanner(os.Stdin)
	out := json.NewEncoder(os.Stdout)
	var retr, spike, total atomic.Int64
	var mu sync.Mutex
	var wg sync.WaitGroup
	var lat [][]float64
	var open []int    // requests of each second that have not finished
	run, seen := 0, 0 // unbroken slow seconds, seconds judged so far
	var recent []float64
	var t0 time.Time
	var c Cmd
	var stop chan struct{}
	// Judges every second that ended at least one second ago. Requests still open then have waited
	// for more than a second and count as slow, so the verdict uses only what is known at that time.
	// It is called at the end of a phase. Without Hold the last second of that phase is still open and
	// is judged at the end of the next one.
	// The count carries over between phases. Reports whether a failure was in progress in this call.
	judge := func() bool {
		upto := min(int(time.Since(t0).Seconds())-1, len(lat))
		failed := false
		mu.Lock()
		for ; seen < upto; seen++ {
			v := append([]float64{}, lat[seen]...)
			for i := 0; i < open[seen]; i++ {
				v = append(v, 9)
			}
			if median(v) > 1 {
				run++
			} else {
				run = 0
			}
			if run >= 5 {
				failed = true
			}
		}
		mu.Unlock()
		return failed
	}
	for sc.Scan() {
		var m Cmd
		if json.Unmarshal(sc.Bytes(), &m) != nil {
			continue
		}
		switch m.Cmd {
		case "begin":
			c = m
			set(b, Cfg{Rows: c.Off.Rows, HoldMs: c.Off.HoldMs})
			idle := 0
			for k := 0; k < 300 && idle < 8; k++ {
				if stats(b).Acquired == 0 {
					idle++
				} else {
					idle = 0
				}
				time.Sleep(100 * time.Millisecond)
			}
			set(b, c.Off)
			retr.Store(int64(c.OffRetries))
			n := c.Warm + c.Total
			spike.Store(int64(c.Warm + c.SpikeAt))
			total.Store(int64(n))
			lat = make([][]float64, n)
			open = make([]int, n)
			run, seen = 0, 0
			recent = nil
			stop = make(chan struct{})
			t0 = time.Now()
			go func(c Cmd, t0 time.Time, lat [][]float64) {
				defer close(stop)
				rng := rand.New(rand.NewSource(c.Seed))
				next := t0
				for {
					if d := time.Until(next); d > 0 {
						time.Sleep(d)
					}
					sec := int(next.Sub(t0).Seconds())
					if sec >= int(total.Load()) {
						return
					}
					rate := c.Rate
					if x := int(spike.Load()); sec >= x && sec < x+3 {
						rate *= 1 + c.Spike
					}
					wg.Add(1)
					mu.Lock()
					open[sec]++
					mu.Unlock()
					r := int(retr.Load())
					go func() {
						defer wg.Done()
						defer func() { mu.Lock(); open[sec]--; mu.Unlock() }()
						st := time.Now()
						code := 0
						for a := 0; a <= r; a++ {
							s1 := time.Now()
							code = attempt(b)
							l := time.Since(s1).Seconds()
							if code == 0 {
								l = 9
							}
							if code != 429 {
								mu.Lock()
								recent = append(recent, l)
								mu.Unlock()
							}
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
					next = next.Add(time.Duration(-math.Log(1-rng.Float64()) / rate * 1e9))
				}
			}(c, t0, lat)
			time.Sleep(time.Until(t0.Add(time.Duration(c.Warm) * time.Second)))
			out.Encode(map[string]any{"ok": 1})
		case "phase":
			set(b, m.Cfg)
			retr.Store(int64(m.Retries))
			s0, c0, st := stats(b), cpu(cg), time.Now()
			if m.Last {
				now := int(st.Sub(t0).Seconds())
				spike.Store(int64(now + m.Dur/2))
				total.Store(int64(now + m.Dur))
			}
			alarm, on := 0, 0.
			mu.Lock()
			recent = nil
			mu.Unlock()
			end := st.Add(time.Duration(m.Dur) * time.Second)
			var s1 Stats
			var c1 float64
			lim := t0.Add(time.Duration(total.Load()) * time.Second)
			if m.Dur < 0 || end.After(lim) {
				end = lim
			}
			for tick := st.Add(time.Second); !tick.After(end.Add(50 * time.Millisecond)); tick = tick.Add(time.Second) {
				time.Sleep(time.Until(tick))
				mu.Lock()
				v := recent
				recent = nil
				mu.Unlock()
				if alarm == 0 && median(v) > 0.5 {
					alarm = 1
					if m.Guard {
						s1, c1, on = stats(b), cpu(cg), time.Since(st).Seconds()
						set(b, c.Off)
						retr.Store(int64(c.OffRetries))
					}
				}
			}
			time.Sleep(time.Until(end))
			if on == 0 {
				s1, c1, on = stats(b), cpu(cg), time.Since(st).Seconds()
			}
			if m.Hold {
				time.Sleep(time.Until(t0.Add(time.Since(t0).Round(time.Second) + time.Second + 20*time.Millisecond)))
			}
			out.Encode(map[string]any{"alarm": alarm, "failed": judge(), "on": on, "t": time.Since(t0).Seconds() - float64(c.Warm), "cpu": (c1 - c0) / on, "pool": float64(s1.Inuse-s0.Inuse) / 1e9 / on / 10})
		case "end":
			<-stop
			set(b, Cfg{Rows: c.Off.Rows, HoldMs: c.Off.HoldMs})
			wg.Wait()
			lat = lat[:total.Load()]
			med := make([]float64, len(lat))
			mu.Lock()
			for i := range lat {
				med[i] = math.Round(1000*median(lat[i])) / 1000
			}
			mu.Unlock()
			out.Encode(map[string]any{"med": med})
		}
	}
}
