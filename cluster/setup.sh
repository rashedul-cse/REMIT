#!/bin/sh
# Builds the images and starts the test stacks. Run it only on a disposable machine: it needs root
# and starts a single-node cluster. Nothing listens outside the machine's own pod network.
#
#   REMIT_DISPOSABLE=1 K3S=/path/to/k3s PG=/usr/lib/postgresql/16 WORK=/var/tmp/remit ./setup.sh
#
# Needs: k3s 1.33.1 with its air-gap images in /var/lib/rancher/k3s/agent/images, PostgreSQL 16,
# Go 1.24 or later, Python 3, openssl and setpriv. Some containers refuse k3s permission to lower
# OOM scores; there, add `restrict_oom_score_adj = true` to its containerd configuration template.
set -eu
[ "${REMIT_DISPOSABLE:-}" = 1 ] || { echo "Set REMIT_DISPOSABLE=1 to confirm that this machine can be thrown away."; exit 1; }
[ "$(id -u)" = 0 ] || { echo "Root is needed."; exit 1; }
K3S=${K3S:-$(command -v k3s)}; PG=${PG:-/usr/lib/postgresql/16}; WORK=${WORK:-/var/tmp/remit}; STACKS=${STACKS:-5}
HERE=$(cd "$(dirname "$0")" && pwd); POD_CIDR=10.42.0.0/16; UIDN=$(id -u postgres); GIDN=$(id -g postgres)
umask 077; mkdir -p "$WORK"; [ -s "$WORK/password" ] || openssl rand -hex 24 | tr -d '\n' > "$WORK/password"; umask 022; chmod 711 "$WORK"

# ---- database image: PostgreSQL, its libraries and a filled data directory with password login
R=$WORK/pgroot; rm -rf "$R"; mkdir -p "$R/data" "$R/etc" "$R/tmp" "$R/run" "$R/dev/shm" "$R/usr/lib/postgresql" "$R/usr/share"; chmod 1777 "$R/tmp"
cp -a "$PG" "$R/usr/lib/postgresql/16"; cp -a /usr/share/postgresql "$R/usr/share/"; [ -d /usr/share/zoneinfo ] && cp -a /usr/share/zoneinfo "$R/usr/share/"
ldd "$PG/bin/postgres" "$PG"/lib/*.so 2>/dev/null | awk '$3 ~ /^\// {print $3} $1 ~ /^\// && !/:$/ {print $1}' | sort -u | while read -r l; do
  case $l in */ld-linux*) d=$R$(dirname "$l") ;; *) d=$R/lib/x86_64-linux-gnu ;; esac   # one place that the loader always searches
  mkdir -p "$d"; cp -L "$l" "$d/"
done
echo "postgres:x:$UIDN:$GIDN::/data:/bin/false" > "$R/etc/passwd"; echo "postgres:x:$GIDN:" > "$R/etc/group"
chown "$UIDN:$GIDN" "$R/data"; D=$R/data/pg; as() { setpriv --reuid "$UIDN" --regid "$GIDN" --clear-groups "$@"; }
S=$(mktemp -d); chown "$UIDN" "$S"; install -m 400 -o "$UIDN" "$WORK/password" "$S/pw"
as "$PG/bin/initdb" -D "$D" -U postgres --pwfile "$S/pw" -A scram-sha-256 --locale=C -E UTF8 > /dev/null
cat >> "$D/postgresql.conf" <<X
listen_addresses='*'
shared_buffers=32MB
max_connections=30
max_parallel_workers_per_gather=0
jit=off
fsync=off
unix_socket_directories='/tmp'
max_wal_size=64MB
timezone='UTC'
log_timezone='UTC'
autovacuum=off
dynamic_shared_memory_type=mmap
X
printf 'local all all scram-sha-256\nhost shop shop %s scram-sha-256\n' "$POD_CIDR" > "$D/pg_hba.conf"
as "$PG/bin/pg_ctl" -D "$D" -o "-c listen_addresses='' -k $S" -w start > /dev/null
PGPASSWORD=$(cat "$WORK/password"); export PGPASSWORD; q() { "$PG/bin/psql" -h "$S" -U postgres -qv ON_ERROR_STOP=1 "$@"; }
printf "CREATE ROLE shop LOGIN NOSUPERUSER PASSWORD '%s';\nCREATE DATABASE shop OWNER shop;\n" "$PGPASSWORD" | q
q -d shop -c "CREATE TABLE products AS SELECT i AS id, (random()*100)::numeric(8,2) AS price, repeat('x',(random()*80)::int+20) AS descr FROM generate_series(1,12000) i; CREATE INDEX ON products(id); GRANT SELECT ON products TO shop"; q -d shop -c "VACUUM ANALYZE products"
as "$PG/bin/pg_ctl" -D "$D" -w -m fast stop > /dev/null; unset PGPASSWORD; rm -rf "$S"

# ---- service image and load drivers
mkdir -p "$WORK/shoproot/tmp"
(cd "$HERE/service" && CGO_ENABLED=0 go build -o "$WORK/shoproot/shop" .); (cd "$HERE/driver" && CGO_ENABLED=0 go build -o "$WORK/driver" .); (cd "$HERE/episode" && CGO_ENABLED=0 go build -o "$WORK/episode" .)
python3 "$HERE/images.py" "$WORK" "$UIDN:$GIDN"

# ---- cluster
pgrep -x k3s-server >/dev/null 2>&1 || (cd "$WORK" && nohup setsid "$K3S" server --disable traefik,servicelb,metrics-server,coredns,local-storage --write-kubeconfig-mode 600 > "$WORK/k3s.log" 2>&1 &)
KUBECONFIG=/etc/rancher/k3s/k3s.yaml; export KUBECONFIG
for _ in $(seq 60); do "$K3S" kubectl get nodes 2>/dev/null | grep -q ' Ready' && break; sleep 2; done
"$K3S" ctr -n k8s.io images import "$WORK/pg.tar"; "$K3S" ctr -n k8s.io images import "$WORK/shop.tar"
"$K3S" kubectl create secret generic shop-db --from-file=password="$WORK/password" --dry-run=client -o yaml | "$K3S" kubectl apply -f -
python3 "$HERE/manifests.py" "$STACKS" 150m "$UIDN" | "$K3S" kubectl apply -f -
"$K3S" kubectl wait --for=condition=Available deployment --all --timeout=180s; "$K3S" kubectl get pods
echo "Ready. Export REMIT_WORK=$WORK REMIT_K3S=$K3S before running the experiments."
