# Advanced ML continuous delivery

FastAPI serves a batched sentiment classification endpoint backed by ONNX Runtime.
This Assignment 3 implementation uses an INT8 ONNX export of CardiffNLP's
sentiment-fine-tuned RoBERTa. The lab example loads plain roberta-base, a
masked-language checkpoint, into a classifier. The base checkpoint does not
contain a trained sentiment head. This project uses a fine-tuned RoBERTa
checkpoint in its place and keeps the lab's input IDs and attention mask.
See [MODEL_NOTICE.md](MODEL_NOTICE.md) for attribution and licensing.

## Run and test on Windows

Requirements are Docker Desktop in Linux-container mode and Python 3 for the
test client. Container execution uses its own Python 3.12. Any recent Python
launcher that runs the standard-library verifier works on the host.

1. Extract the ZIP and open the inner advanced-ml-cd folder in File Explorer.
2. In the address bar type powershell and press Enter. Run the following lines
   in order, waiting for each to finish.

```powershell
py download_model.py
docker build -t sentiment-local:1 .
docker run --name sentiment-cd -d -p 127.0.0.1:8083:8000 sentiment-local:1
py verify.py
```

If the container has just started, give it a moment before running verify.py.
If it still fails to connect, use docker logs sentiment-cd. Use
docker stop sentiment-cd when finished. Use docker start sentiment-cd to retest.

You can also open http://127.0.0.1:8083/docs, expand POST /predict, click Try it
out and send {"texts":["An excellent experience","A terrible experience"]}.
GET /health reports the loaded model version. Predictions preserve input order.
Malformed requests receive HTTP 422 and bodies over 80 KiB receive HTTP 413.
The API uses one ONNX session and limits concurrent inference to four workers
per service process. Logs record a generated request ID, status, duration and
model version. They omit user text.

## Publish and verify on GitHub

1. In GitHub Desktop select File > Add Local Repository. Choose the extracted
   advanced-ml-cd folder, then choose create a repository here if prompted.
   Leave Initialize with a README unchecked because one is already included.
   Ensure the branch is main.
2. Confirm the initial commit includes Dockerfile, download_model.py and
   .github/workflows/ci-cd.yml. Publish to GitHub as advanced-ml-cd. Choose
   public visibility only if the course and all model licenses permit it.
   Otherwise arrange instructor access.
3. Open the GitHub repository and click Actions > Sentiment container CI/CD.
   On pushes to main, it verifies and downloads the model assets, builds the image, starts it, runs the HTTP tests
   and saves benchmark output as a run artifact. After all checks pass it
   publishes the same image to GHCR under its commit SHA. The job uses the
   built-in GitHub token. Organization policies may restrict package publishing.
4. Capture the green run, benchmark output, and optional local test output.
   The development latency threshold is 750 ms p95 over 80 requests using
   eight concurrent clients. This is a regression gate for this service and does
   not represent a production service-level objective.
5. Copy the repository URL and the Actions run URL into the course portal,
   together with the PDF. Link to the README if the portal asks for separate
   documentation. Keep the two previous assignments' repositories separate.

## Kubernetes provisioning and autoscaling

infra/manifest.yaml defines a namespace, Deployment, Service and CPU-based
HorizontalPodAutoscaler. Use a Kubernetes context dedicated to this assignment.
The cluster needs access to the image and a working Metrics API such as a
configured Metrics Server. Check the context with kubectl config current-context
and metrics with kubectl top nodes before applying the manifest.

For Docker Desktop Kubernetes with a shared local image store, build the local
image above and run these commands. If your cluster has a separate image store,
load the image into that cluster or replace sentiment-local:1 in the manifest
with the tested GHCR image tag or digest and configure image-pull access first.

```powershell
kubectl apply -f infra/manifest.yaml
kubectl -n ml-cd rollout status deploy/sentiment
kubectl -n ml-cd get deployment,service,hpa
kubectl -n ml-cd port-forward service/sentiment 8083:8000
```

Stop the local Docker container first if it uses port 8083. While the port
forward is open, run py verify.py from a second PowerShell window to verify
service reachability. To observe scaling, serve sustained traffic through the
cluster Service and watch kubectl -n ml-cd get hpa -w. An HPA will only scale if
metrics are available and sustained demand exceeds its target. The manifest
sets one to three replicas with a 60% average CPU target relative to requests.
A passing benchmark does not by itself prove a scaling event. Retain the HPA
output if you observe a change in replica count. The deployment uses rolling
updates. The report discusses blue-green and canary strategies.

## Prediction API

For the lab-compatible form, send {"text":"I love this product!"} to
POST /predict. The response includes a boolean positive and the label, score
and model version. A neutral label has positive=false and remains neutral
in the label field. For batched requests, send {"texts":["Great!","Terrible!"]}.
The API keeps the model's three classes. The tokenizer truncates to 128
tokens to bound inference cost. The model was fine-tuned on English tweets,
so the results should be validated for other domains before production use.

The downloaded assets are excluded from Git and copied into the Docker image.
The downloader pins a Hugging Face revision and verifies SHA-256 for both
files. For a clean checkout, run py download_model.py before docker build.
