"""Prints the manifests of n identical stacks: python manifests.py n cpu_limit postgres_uid"""
import sys
n, cpu, uid = int(sys.argv[1]), sys.argv[2], sys.argv[3]
SEC = 'securityContext: {allowPrivilegeEscalation: false, runAsNonRoot: true, capabilities: {drop: [ALL]}}'
for i in range(n):
    print(f"""apiVersion: v1
kind: Pod
metadata: {{name: pg-{i}, labels: {{app: pg-{i}}}}}
spec:
  automountServiceAccountToken: false
  securityContext: {{runAsUser: {uid}}}
  containers:
  - name: pg
    image: pg:1
    imagePullPolicy: Never
    {SEC}
    resources: {{limits: {{cpu: {cpu}, memory: 300Mi}}, requests: {{cpu: 50m, memory: 64Mi}}}}
---
apiVersion: v1
kind: Service
metadata: {{name: pg-{i}}}
spec: {{selector: {{app: pg-{i}}}, ports: [{{port: 5432}}], clusterIP: 10.43.7.{10 + i}}}
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {{name: pg-{i}}}
spec:
  podSelector: {{matchLabels: {{app: pg-{i}}}}}
  policyTypes: [Ingress]
  ingress: [{{from: [{{podSelector: {{matchLabels: {{app: shop-{i}}}}}}}], ports: [{{port: 5432}}]}}]
---
apiVersion: apps/v1
kind: Deployment
metadata: {{name: shop-{i}}}
spec:
  replicas: 1
  selector: {{matchLabels: {{app: shop-{i}}}}}
  template:
    metadata: {{labels: {{app: shop-{i}}}}}
    spec:
      automountServiceAccountToken: false
      securityContext: {{runAsUser: 65534}}
      containers:
      - name: shop
        image: shop:1
        imagePullPolicy: Never
        {SEC}
        env:
        - {{name: DB, value: "10.43.7.{10 + i}:5432"}}
        - {{name: DB_PASSWORD, valueFrom: {{secretKeyRef: {{name: shop-db, key: password}}}}}}
        readinessProbe: {{httpGet: {{path: /stats, port: 8080}}, periodSeconds: 2}}
---
apiVersion: v1
kind: Service
metadata: {{name: shop-{i}}}
spec: {{selector: {{app: shop-{i}}}, ports: [{{port: 80, targetPort: 8080}}], clusterIP: 10.43.7.{100 + i}}}
---""")
