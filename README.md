# YouTube Sentiment Insights

Analyze viewer feedback without reading every comment individually. Open a YouTube watch page, launch the Chrome extension, and review the sentiment breakdown, changes over time, frequently used words and individual predictions.

**Training** uses labeled Reddit comments. **Inference** uses comments fetched from the active YouTube page when the popup opens. This is on-demand analysis of a sample, not a continuous stream or a measure of every viewer's opinion.

| Prediction | Meaning | Example |
| --- | --- | --- |
| `1` | Positive | “The example finally made it clear!” |
| `0` | Neutral | “Where is the notebook?” |
| `-1` | Negative | “The audio was hard to follow.” |

[Setup](#setup) · [Experiments](#experiments) · [DVC pipeline](#dvc-pipeline) · [API and extension](#api-and-extension) · [AWS deployment](#aws-deployment) · [Troubleshooting](#troubleshooting) · [Cleanup](#cleanup)

## Architecture

```mermaid
flowchart TD
    A[Reddit CSV] --> B[DVC ingestion and split]
    B --> C[NLTK preprocessing]
    C --> D[TF-IDF and LightGBM training]
    C --> E[Held-out evaluation]
    D --> E
    E --> F[MLflow on EC2]
    F --> G[S3 artifacts]
    F --> H[Model registry]
    D --> I[Local model and vectorizer]
    I --> J[Flask API]
    H -. Optional model loading .-> J
    K[YouTube Data API] --> L[Chrome extension]
    L -->|Comments and timestamps| J
    J -->|Labels and charts| L
```

DVC tracks how files are produced. MLflow compares experiments and records model versions. S3 stores artifacts. GitHub Actions builds the application image, Amazon ECR stores it, and a self-hosted runner on EC2 deploys it.

### How to use this guide

Run the commands from the repository root in Windows PowerShell unless a step specifies Bash on Ubuntu.

Replace placeholders with your own repository URL, dataset location, AWS resources and host names. Check the example paths against your checkout and use the parameter values saved in your selected MLflow run.

## Setup

### 1. Prepare the project

Install Git, a compatible Python version, Docker and the AWS CLI. Use Chrome and optionally Postman. The notebooks can run in Colab or Jupyter. For the cloud portion, prepare an AWS account, a GitHub repository and a Google Cloud project.

For a fresh checkout, replace the repository URL first. Skip the first two commands if already inside the project.

```powershell
git clone https://github.com/YOUR_USERNAME/YouTube-Sentiment-Insights.git
Set-Location YouTube-Sentiment-Insights
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

If the existing `youtube` environment already works, activate it instead of creating another. If the requirements do not include `-e .` and the project has a `setup.py`, run `python -m pip install -e .` to make local imports available.

| Location | Purpose |
| --- | --- |
| `notebooks/` | EDA, baseline, comparison and tuning notebooks |
| `src/data/` | Data ingestion and text preprocessing |
| `src/model/` | Training, evaluation and registration |
| `data/raw/` and `data/interim/` | Original splits and cleaned splits |
| `params.yaml` | Split size, vectorizer settings and model parameters |
| `dvc.yaml` and `dvc.lock` | Stage definitions and recorded dependency versions |
| `flask_api/main.py` | Model loading, prediction and visualization routes |
| Chrome extension directory | `manifest.json`, `popup.html` and `popup.js` |
| `Dockerfile` and `.github/workflows/cicd.yaml` | Container build and automated deployment |

### 2. Load and inspect the dataset

1. Open the preprocessing notebook and locate the Reddit sentiment CSV used by the ingestion script. Use the same source for both.
2. Confirm the text and target columns. A common spelling is `clean_comment` and `category`. Keep the spelling consistent across notebooks and scripts.
3. Check shape, types, missing values, duplicates, whitespace-only comments and label counts.
4. Drop missing text or labels, trim whitespace, remove empty rows and deduplicate before splitting. Inspect repeated comments with contradictory labels separately.
5. Compare class counts before and after cleaning. Check whether negative comments are underrepresented.

```python
import pandas as pd

df = pd.read_csv("REPLACE_WITH_RAW_CSV_URL_OR_LOCAL_PATH")
print(df.shape, df.columns.tolist())
print(df.isna().sum(), df.duplicated().sum())
df = df.dropna(subset=["clean_comment", "category"]).copy()
df["clean_comment"] = df["clean_comment"].str.strip()
df = df[df["clean_comment"].ne("")].drop_duplicates()
assert set(df["category"].unique()) <= {-1, 0, 1}
print(df["category"].value_counts())
```

### 3. Explore and normalize text

- Plot class counts, comment lengths and word counts. Compare distributions by class with histograms, box plots and scatter plots.
- Count stop words, inspect special characters and compare common words before and after preprocessing. Generate overall and class-specific word clouds.
- Lowercase, normalize newlines and whitespace, and clean punctuation and unwanted characters. Preserve meaningful negations before removing punctuation.
- Tokenize and remove stop words while retaining sentiment cues such as **no, not, but, however** and **yet**. Removing “not” from “not good” reverses the meaning.
- Lemmatize with NLTK WordNet, rejoin tokens and check for comments that became empty. Reuse the same preprocessing function at prediction time.

```powershell
python -m nltk.downloader stopwords wordnet omw-1.4
```

The word clouds contain many references to Indian politics. A model trained on this vocabulary can misread technical questions, sarcasm, slang or multilingual comments. Review a labeled sample from the target channel before relying on its scores.

### 4. Set up remote MLflow

1. Create a private S3 bucket for artifacts. Pick a unique name and record its region.
2. Launch an Ubuntu EC2 instance for tracking. Attach an instance role with access to list the bucket and read/write the artifact prefix. Keep the tracking database on persistent storage and back it up before terminating the instance.
3. Allow SSH only from your IP. The example below uses an SSH tunnel so MLflow can stay on the instance's loopback interface.
4. Connect to the instance and run the following in Bash. Replace the bucket name.

```bash
sudo apt-get update
sudo apt-get install -y python3-venv
mkdir -p ~/mlflow
cd ~/mlflow
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mlflow boto3
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri "sqlite:///$HOME/mlflow/mlflow.db" \
  --serve-artifacts --artifacts-destination s3://YOUR_BUCKET/mlflow
```

5. Keep the server running. In a separate local PowerShell terminal, forward local port **5001** to remote port **5000**. This leaves local port **5000** available for Flask.

```powershell
ssh -i .\tracking.pem -N -L 5001:127.0.0.1:5000 ubuntu@YOUR_TRACKING_HOST
```

6. In the project terminal, set the tracking URI before launching Python or Jupyter. Open [MLflow](http://127.0.0.1:5001) to check the connection.

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
```

7. Run this test in the local notebook. A remote Colab notebook has its own localhost and needs a reachable, authenticated tracking endpoint.

```python
import mlflow

mlflow.set_experiment("YouTube-Tracking-Check")
with mlflow.start_run(run_name="connection-test") as run:
    mlflow.log_param("source", "notebook")
    mlflow.log_text("Artifact upload succeeded", "check.txt")
    print(run.info.run_id, mlflow.get_artifact_uri())
```

Confirm that the run appears in MLflow, that `check.txt` opens, and that the object exists under the S3 prefix. Parameters and metrics live in the tracking database. Logging a metric alone does not upload a model. With the proxy configuration above the server handles S3 access. For direct S3 access, configure the client identity too and verify it with `aws sts get-caller-identity`.

## Experiments

### 5. Establish a baseline and compare alternatives

Use one consistent stratified split and random seed. Keep the final test set untouched during tuning. Fit TF-IDF and apply any resampling **only to the training portion of each fold**. Transform validation and test comments with the fitted vectorizer.

| Experiment | What to compare |
| --- | --- |
| Random Forest baseline | Fit CountVectorizer with a 10,000-feature limit and train a Random Forest classifier. |
| Bag of Words vs TF-IDF | Compare unigram, bigram and trigram settings at 5,000 features. Check how often each representation captures negative feedback. |
| Vocabulary size | Compare feature limits from 1,000 to 10,000 and review how the vocabulary size affects minority-class predictions. |
| Class imbalance | Compare class weights, SMOTE, ADASYN, random undersampling and SMOTEENN on the training folds. |
| Model selection and tuning | Compare classifiers, including XGBoost and LightGBM. Use Optuna to search parameters and record the best trial. |
| Stacking | Compare a stack involving LightGBM, logistic regression and KNN with tuned LightGBM. Similar results favor the simpler single model. |

For each MLflow run, log the model name, vectorizer, n-gram range, vocabulary cap, sampling strategy, hyperparameters, accuracy, precision, recall and F1 for each class. Save the confusion matrix, classification report, fitted vectorizer and model. Compare macro F1 alongside negative recall. A high overall score can hide missed complaints.

The pipeline uses **LightGBM with TF-IDF** and a 1,000-feature cap. Copy the selected n-gram range, sampling strategy and model parameters into `params.yaml`. Use `(1, 3)` for unigrams through trigrams or `(3, 3)` for trigrams alone. Check that the training script uses the same settings as the selected run.

## DVC pipeline

### 6. Convert notebooks into repeatable stages

Run from the Git repository root. Use `dvc init` only for a project without a `.dvc` directory. For an existing checkout, inspect the pipeline first.

```powershell
git status
if (-not (Test-Path .dvc)) { dvc init }
Get-Content params.yaml
Get-Content dvc.yaml
dvc dag
```

Define each stage in `dvc.yaml` with its command, dependencies, relevant parameters and outputs. The following names are illustrative. Use the stage keys shown by your own file.

| Stage | Operation | Check before proceeding |
| --- | --- | --- |
| `data_ingestion` | Load CSV, remove missing and duplicate rows, split using configured test size | Training and test CSVs exist under `data/raw/` with text and labels |
| `data_preprocessing` | Apply the shared text cleaner to both splits | Cleaned training and test CSVs exist under `data/interim/` |
| `model_building` | Fit TF-IDF on training text, apply configured balancing, train LightGBM | Both the fitted vectorizer and classifier are saved |
| `model_evaluation` | Transform held-out text, predict and log the evaluation run | MLflow shows metrics and artifacts. A JSON file records run ID and model location |
| `model_registration` | Read the JSON and register the matching model | The intended registered model has a new version |

For a first build, add each stage and run `dvc repro` after adding it. For a complete checkout, configure MLflow before running all five stages.

```powershell
dvc repro
dvc status
dvc dag
```

DVC can skip unchanged stages. Changing a declared model parameter should rerun training and affected downstream stages. Track scripts, shared preprocessing code and parameter keys as dependencies. A changed CSV behind an unchanged URL can go unnoticed, so pin the source version or track the downloaded input.

### 7. Evaluate and register the model

1. Confirm that evaluation uses the intended tracking URI. Check for a hardcoded URI overriding the environment variable.
2. Load the saved classifier and vectorizer. Call `transform` on test comments, then `predict`. Never refit the vectorizer on test comments.
3. Log results under the **DVC Pipeline Runs** experiment. Record the model URI returned by MLflow and the current run ID in the evaluation JSON.
4. Pass that JSON to the registration stage. Register the logged model using the same name the Flask loader expects. Configure the loader to use the intended model version or alias.
5. Open the version in MLflow, follow its source run and verify the vectorizer belongs to that run. Save both artifacts together when deploying locally.

Commit `dvc.yaml`, `dvc.lock`, `params.yaml`, source files and appropriate ignore rules. Keep credentials, datasets, environments and generated model binaries out of Git. MLflow's artifact bucket does not automatically configure a DVC remote. Use `dvc pull` only if a remote was configured and the outputs were pushed there.

## API and extension

### 8. Start Flask and test predictions

Flask can load a registered MLflow model with its matching local vectorizer or load both files locally. Choose one loader, check the paths and use only trusted artifacts.

```powershell
python .\flask_api\main.py
```

Open [the local API](http://127.0.0.1:5000/) and check the root response. Keep Flask running. In a second terminal, send a batch of comments.

```powershell
$base = "http://127.0.0.1:5000"
$body = @{ comments = @(
    "Great explanation, I learned a lot!",
    "Very poor explanation.",
    "Where is the dataset?"
) } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/predict" -ContentType "application/json" -Body $body
```

For Postman, select **POST**, enter `http://127.0.0.1:5000/predict`, choose **Body → raw → JSON** and send the following.

```json
{
  "comments": [
    "Great explanation, I learned a lot!",
    "Very poor explanation.",
    "Where is the dataset?"
  ]
}
```

Check that each input maps to a sentiment in `{-1, 0, 1}`. Inspect the returned comment alongside its label. The exact predictions depend on the trained model. A request can succeed even when the model misclassifies an example.

### 9. Connect the Chrome extension

1. In [Google Cloud Console](https://console.cloud.google.com/), select a project, enable **YouTube Data API v3**, and create an API key restricted to that API.
2. Locate the folder containing `manifest.json`. The manifest declares permissions and the popup. The HTML/CSS defines the display. The JavaScript reads the content ID from the active YouTube URL, fetches comments and calls Flask.
3. For a private local test, configure the key where the popup expects it. Keep it out of commits. A distributed extension exposes bundled keys, so move the YouTube request to a backend before sharing it publicly.
4. Set the popup's API base URL to `http://127.0.0.1:5000`. Ensure its manifest grants access to the required API hosts. Keep the hostname consistent.
5. Open `chrome://extensions/`, enable **Developer mode**, click **Load unpacked**, and select the directory directly containing the manifest. Pin the extension.
6. Open a public YouTube watch page with comments enabled and click the extension. If predictions work but charts are missing, continue with step 10.

### 10. Add timestamps, charts and the final dashboard

Match each request in `popup.js` to a Flask route in `main.py`. Check the actual decorators before changing route names.

```powershell
Select-String -Path .\flask_api\main.py -Pattern '@app\.(route|get|post)'
Get-ChildItem -Recurse -Filter popup.js | Select-Object FullName
```

| Feature | Expected behavior |
| --- | --- |
| Timestamped prediction | Keep the publication time paired with the original text and predicted class |
| Summary | Show total and unique comment counts, average length and mean sentiment |
| Sentiment chart | Divide each class count by the number of classified comments |
| Trend graph | Group timestamped predictions by time and show how sentiment changes |
| Word cloud | Highlight frequent words from the sampled comments |
| Comment list | Display top comments with their individual sentiment labels |

Calculate mean sentiment from the predicted labels. Calculate each class share separately. If no comments are available, show an empty state and skip division.

The number of comments depends on sorting and pagination. After editing JavaScript, HTML or the manifest, click **Reload** on the extension card and reopen the popup. After editing Python, restart Flask if automatic reload is disabled.

## AWS deployment

### 11. Containerize the Flask API

Train the model through DVC, then test the container with **POST /predict**. Use the following port mapping throughout deployment.

| Component | Address used in this guide |
| --- | --- |
| Tracking server | EC2 loopback port 5000, forwarded to local 5001 |
| Local Flask development | `http://127.0.0.1:5000` |
| Flask inside Docker | `0.0.0.0:5000` |
| Docker host | `127.0.0.1:8080` mapped to container port 5000 |
| Shared extension | HTTPS address of the deployed API |

The following example assumes Python 3.11-compatible dependencies, a Flask object named `app` in `flask_api/main.py`, and local artifact loading. Match the Python and library versions used for training.

1. Set the local loader to read `/app/models/model.pkl` and `/app/models/vectorizer.pkl` inside Docker. Use paths relative to the project root for local development. The example mounts both files at runtime.
2. Add a `.dockerignore` before building. Exclude secrets and generated files. Adjust the extension folder pattern if necessary.

```text
.git
.github
.venv
.env*
.aws
*.pem
*.key
*.csv
*.pkl
*.pickle
**/popup.js
data/
models/
notebooks/
.dvc/cache/
mlruns/
mlflow.db
__pycache__/
```

3. Put this example in the repository-root `Dockerfile`. Ensure importing `main.py` does not start the development server. Keep `app.run(...)` inside the Python main guard.

```dockerfile
FROM python:3.11-slim
WORKDIR /app
ENV MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY . .
RUN python -m pip install --no-cache-dir -r requirements.txt gunicorn \
    && python -m nltk.downloader -d /usr/local/share/nltk_data stopwords wordnet omw-1.4
EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--timeout", "120", "flask_api.main:app"]
```

4. Place the matching local files in `models/` under the two names above. Build and test the image in PowerShell.

```powershell
docker build -t youtube-sentiment:local .
docker run --detach --name yt-local -p 127.0.0.1:8080:5000 --mount "type=bind,source=$($PWD.Path)\models,target=/app/models,readonly" youtube-sentiment:local
docker logs yt-local
$base = "http://127.0.0.1:8080"
Invoke-RestMethod -Method Post -Uri "$base/predict" -ContentType "application/json" -Body $body
```

Use the same PowerShell session that defined `$body` in step 8. Stop and remove this test container with `docker rm -f yt-local` when finished.

### 12. Prepare IAM, ECR and the application host

The workflow has three jobs. **Continuous integration** checks the code. **Continuous delivery** builds and pushes the image. **Continuous deployment** pulls the image onto EC2 and starts the application. An application release does not retrain LightGBM.

1. Use the AWS region that contains your ECR repository, such as `ap-south-1` for Mumbai.
2. Create a private ECR repository such as `youtube-sentiment-insights`. Record its full URI. Split it into the registry hostname and repository name for the workflow.
3. Give the build identity permission to authenticate and push to that repository. Give the application EC2 instance a role that can authenticate and pull the image. For ongoing use, prefer short-lived credentials through GitHub OIDC.
4. Launch a separate Ubuntu EC2 instance with enough memory and disk for Docker, the model and current and previous images. Review costs before launching.
5. Connect as the Ubuntu user. Install Docker, AWS CLI and curl. The commands below assume an Ubuntu image with the `awscli` package available. If it is unavailable, install AWS CLI separately before continuing.

```bash
sudo apt-get update
sudo apt-get install -y docker.io curl
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
sudo apt-get install -y awscli
```

6. Sign out and reconnect so the group change takes effect. Verify the services as the same user that will run GitHub Actions.

```bash
docker version
docker run --rm hello-world
aws --version
aws sts get-caller-identity
sudo install -d -m 755 -o "$USER" /opt/youtube-sentiment/models
```

7. Copy the trusted model pair from the local project using PowerShell. This is how the example supplies artifacts excluded from the Git checkout and image.

```powershell
scp -i .\app.pem .\models\model.pkl .\models\vectorizer.pkl ubuntu@YOUR_APP_HOST:/opt/youtube-sentiment/models/
```

Record the associated MLflow run ID. For later model changes, prepare a new matched pair and preserve the previous version for rollback.

### 13. Register the self-hosted runner

1. In the GitHub repository, open **Settings → Actions → Runners → New self-hosted runner**.
2. Select Linux and the architecture of the application instance. Run the exact download, verification, extraction and configuration commands GitHub generates on that EC2 host. The registration token is temporary.
3. Choose a runner name and keep the default labels. The workflow selects a runner by its **labels**. Add a custom label if more than one host can accept deployments.
4. Start it interactively with `./run.sh` for a temporary test, or install it as a service from the runner directory for persistent operation.

```bash
sudo ./svc.sh install "$USER"
sudo ./svc.sh start
sudo ./svc.sh status
```

5. Confirm the runner shows **Idle** in GitHub. Use a dedicated runner for trusted deployment jobs. Do not execute untrusted pull request code on the deployment host.

### 14. Configure GitHub Actions

Under **Settings → Secrets and variables → Actions**, add the following repository secrets for the key-based example. Use the names referenced by your workflow. The two AWS keys belong to the same build identity.

| Secret | Example or source |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | Build identity's access key ID |
| `AWS_SECRET_ACCESS_KEY` | Corresponding secret access key |
| `AWS_REGION` | `ap-south-1` if using Mumbai |
| `AWS_ECR_LOGIN_URI` | `123456789012.dkr.ecr.ap-south-1.amazonaws.com` without scheme or repository |
| `ECR_REPOSITORY_NAME` | `youtube-sentiment-insights` |

The workflow checks Python syntax, tags the image with the Git commit and uses the EC2 role to pull it. It tests the replacement on a temporary port and restores the previous container if the final prediction check fails.

```yaml
name: Deploy YouTube sentiment API
on:
  push:
    branches: [main]
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: youtube-sentiment-production
  cancel-in-progress: false

env:
  AWS_REGION: ${{ secrets.AWS_REGION }}
  REGISTRY: ${{ secrets.AWS_ECR_LOGIN_URI }}
  REPOSITORY: ${{ secrets.ECR_REPOSITORY_NAME }}

jobs:
  integration:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: python -m compileall -q src flask_api

  delivery:
    needs: integration
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ${{ secrets.AWS_REGION }}
      - name: Build and push
        run: |
          set -euo pipefail
          image="$REGISTRY/$REPOSITORY:$GITHUB_SHA"
          aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$REGISTRY"
          docker build -t "$image" .
          docker push "$image"

  deployment:
    needs: delivery
    runs-on: [self-hosted, linux, x64]
    if: github.ref == 'refs/heads/main'
    steps:
      - name: Pull, test and replace the API
        shell: bash
        run: |
          set -euo pipefail
          image="$REGISTRY/$REPOSITORY:$GITHUB_SHA"
          models=/opt/youtube-sentiment/models
          test -s "$models/model.pkl"
          test -s "$models/vectorizer.pkl"
          aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$REGISTRY"
          docker pull "$image"
          check_api() {
            curl -fsS --retry 12 --retry-delay 3 --retry-all-errors --max-time 10 \
              -H 'Content-Type: application/json' -d '{"comments":["Very helpful"]}' \
              "http://127.0.0.1:$1/predict"
          }
          docker rm -f yt-candidate 2>/dev/null || true
          trap 'docker rm -f yt-candidate >/dev/null 2>&1 || true' EXIT
          docker run -d --name yt-candidate -p 127.0.0.1:8081:5000 -v "$models:/app/models:ro" "$image"
          check_api 8081
          docker rm -f yt-candidate
          docker rm -f yt-previous 2>/dev/null || true
          if docker container inspect yt-api >/dev/null 2>&1; then
            docker stop yt-api
            docker rename yt-api yt-previous
          fi
          if docker run -d --restart unless-stopped --name yt-api -p 127.0.0.1:8080:5000 -v "$models:/app/models:ro" "$image" && check_api 8080; then
            echo "Deployment passed"
          else
            docker logs yt-api || true
            docker rm -f yt-api || true
            docker rename yt-previous yt-api && docker start yt-api || true
            exit 1
          fi
```

Save the workflow as `.github/workflows/cicd.yaml`. This example assumes an x64 runner, Docker access, a recent curl with retry support and sufficient memory for two containers during testing. Rollback restores the old image using the same mounted files. Keep the previous model files separately if changing models.

### 15. Trigger the first deployment

Review the files before pushing. If the project already has the intended commit on `main`, skip the commit commands and push the existing commit.

```powershell
git status
git remote -v
git add README.md Dockerfile .dockerignore .github/workflows/cicd.yaml
git diff --cached --stat
git commit -m "Deploy YouTube sentiment API through GitHub Actions"
git push -u origin main
```

1. Open the repository's **Actions** tab. Follow integration, delivery and deployment in order.
2. In ECR, verify the new image tag matches the pushed commit.
3. On the application instance, check the container and test the prediction route.

```bash
docker ps
docker logs --tail 50 yt-api
curl -fsS -H 'Content-Type: application/json' \
  -d '{"comments":["Excellent explanation","The sound was unclear"]}' \
  http://127.0.0.1:8080/predict
```

### 16. Verify the deployed extension

Verify the deployed prediction endpoint first, then check the dashboard in Chrome.

For a private test, leave port 8080 bound to loopback and start this tunnel on your computer.

```powershell
ssh -i .\app.pem -N -L 18080:127.0.0.1:8080 ubuntu@YOUR_APP_HOST
```

1. Set `$base = "http://127.0.0.1:18080"` in the PowerShell session with the test body and repeat step 8's request.
2. Update **every** Flask URL in `popup.js`, including chart requests, to use the tunnel URL. For shared access, put an authenticated HTTPS reverse proxy in front of port 8080 and use its public URL instead. Allow HTTPS in the security group for intended clients.
3. Update extension host permissions and any backend origin restrictions. Reload the extension and refresh the YouTube page.
4. Check totals, sample predictions, chart, word cloud and trend graph. Confirm requests appear in EC2 container logs with local Flask stopped.

### 17. Deploy later changes

The workflow handles both first-time deployments and container replacements. Push a reviewed change to `main`, verify the new image tag and repeat the smoke test. A single-host replacement can briefly interrupt service.

Changes to popup files still require reloading or distributing the updated extension. Changes to training data or parameters require a new pipeline run, evaluation, registration and a matching model/vectorizer release.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| MLflow UI is unreachable | Verify EC2 is running, the tracking process is active, and the SSH tunnel is open. Include `http://` in the tracking URI. |
| MLflow runs appear but S3 looks empty | Log an actual file, inspect the run's artifact URI, check bucket permissions and try a fresh experiment after changing storage configuration. |
| DVC skips a stage | Run `dvc status`. Check declared inputs, outputs and parameters. Avoid forcing registration repeatedly because it can create additional versions. |
| Predictions look wrong | Check class mapping, preserved negations, training vocabulary, test examples and whether both artifacts came from one run. |
| API works but extension fails | Inspect the popup console and network requests. Check YouTube API restrictions, quota, the ID extracted from the URL, disabled comments, manifest permissions and each endpoint URL. |
| GitHub job stays queued | Check runner status and labels. A stopped EC2 instance cannot accept jobs. |
| ECR login or pull fails | Verify the region, registry hostname, repository, image tag and the EC2 role separately from the build credentials. |
| Container exits or returns an error | Read `docker logs yt-api`. Verify import path, model mounts, NLTK data, dependency versions and container port. |

## Cleanup

### 18. Remove temporary resources

Back up the files needed to reproduce the project before deleting resources.

1. Disable automatic deployments and remove the temporary runner from GitHub. Stop and uninstall its service if the machine will be reused.
2. Save the chosen model, fitted vectorizer, evaluation results, run ID, parameters and tracking database. Check that backups can be read.
3. Stop or terminate the application and tracking instances as appropriate. Termination can delete local data. Review remaining EBS volumes, snapshots and allocated public IP addresses.
4. Remove unneeded ECR images and delete the repository only if it is dedicated to this project. Review S3 artifacts and any retained versions separately.
5. Remove GitHub deployment secrets, deactivate and delete temporary access keys, and remove the dedicated IAM user or role when no longer used. Revoke unused YouTube API keys.
6. Review AWS billing for resources still generating charges.

The project can still run locally using the saved model pair, Flask and the unpacked Chrome extension.
