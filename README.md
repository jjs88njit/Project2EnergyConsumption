# CS 643 Programming Assignment 2 — Parallel Energy Consumption Prediction

Distributed machine learning application built in **Java 17** with **Apache Spark 3.5 (MLlib)** on **Amazon Web Services (AWS)** to predict building energy consumption. Model training executes in parallel across a **4-node Amazon EMR cluster** (`1 Primary + 3 Core` EC2 instances), while inference runs independently on a **single Ubuntu EC2 instance** both natively and inside a self-contained **Docker** container.

## 1. Repository & Container Links

| Deliverable | Link / Tag |
| :--- | :--- |
| **GitHub Repository** | <https://github.com/jjs88njit/Project2EnergyConsumption> |
| **Docker Hub Repository** | <https://hub.docker.com/r/jjs888/energy-predictor> |
| **Public Docker Image** | `jjs888/energy-predictor:latest` |
| **Best Validation Performance** | **RMSE = `0.013731`** · $R^2$ **= `1.000000`** (`OLS LinearRegression`) |

## 2. Quick Start — Running Prediction With Docker (TA Test Command)

The Docker image `jjs888/energy-predictor:latest` bundles OpenJDK 17 (`eclipse-temurin:17-jre-jammy`), all required Apache Spark MLlib runtime dependencies, and the pre-trained `PipelineModel` (`/app/saved-model`). No Spark cluster or local Java/Spark installation is required.

Mount the host directory containing your test CSV file (e.g., `TestDataset.csv`) to `/data` using `-v` and pass the test file path as the command-line parameter:

```bash
sudo docker run --rm \
  -v /path/to/host/folder:/data \
  jjs888/energy-predictor:latest \
  /data/TestDataset.csv
```

*(Note: Because `WORKDIR /data` and automatic path resolution are configured in `PredictEnergy.java`, passing either `/data/TestDataset.csv` or `TestDataset.csv` works identically.)*

Example using `ValidationDataset.csv` from the project root:

```bash
sudo docker run --rm \
  -v $(pwd)/data:/data \
  jjs888/energy-predictor:latest \
  /data/ValidationDataset.csv
```

## 3. Project Architecture

```text
Project2EnergyConsumption/
├── pom.xml                  # Java 17 + Spark 3.5.3 + maven-shade-plugin (thin JAR & standalone Uber-JAR)
├── Dockerfile               # Self-contained OpenJDK 17 JRE container bundling JAR + saved-model
├── README.md                # Setup, EMR training, standalone/Docker prediction, and AI usage report
├── saved-model/             # Serialized winning Spark MLlib PipelineModel from 4-node EMR training
├── data/
│   ├── TrainingDataset.csv  # 800 building records used for parallel training
│   └── ValidationDataset.csv# 200 building records used for model selection & validation
└── src/
    └── main/
        ├── java/com/njit/cs643/
        │   ├── DataUtils.java      # CSV schema loading, header/value whitespace trimming, Double casting
        │   ├── TrainModel.java     # Distributed EMR model training & 5-pipeline validation benchmark
        │   └── PredictEnergy.java  # Single-node & Docker inference entry point printing MLlib RMSE
        └── resources/
            └── log4j2.properties   # Suppresses verbose Spark INFO startup logs
```

## 4. Step-by-Step Cloud Environment Setup (Ubuntu EC2 & Amazon S3)

### 4.1 Provision Single Ubuntu EC2 Instance & Install Toolchain

1. Launch a single **Ubuntu Server 24.04 LTS** EC2 instance (`t3.medium`, 2 vCPU, 4 GB RAM, 20 GB gp3 EBS) in `us-east-1` with inbound SSH (port 22) enabled.
2. Connect to the Ubuntu EC2 instance via SSH and install OpenJDK 17, Maven, Docker, and AWS CLI v2 (Ubuntu 24.04 uses the official AWS CLI v2 installer rather than the retired `awscli` apt package):

```bash
sudo apt update
sudo apt install -y openjdk-17-jdk maven docker.io git unzip curl

curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip -q awscliv2.zip
sudo ./aws/install
rm -rf aws awscliv2.zip

sudo usermod -aG docker ubuntu
newgrp docker

java -version && mvn -version && aws --version && docker --version
```

### 4.2 Clone Repository & Build Maven Artifacts

```bash
git clone https://github.com/jjs88njit/Project2EnergyConsumption.git
cd Project2EnergyConsumption
mvn clean package
```

`mvn clean package` generates two JARs in `target/`:
* `target/original-energy-prediction.jar` — thin JAR uploaded to S3/EMR for cluster training.
* `target/energy-prediction.jar` — shaded standalone Uber-JAR with merged `META-INF/services` providers and Java 17 `Add-Opens` manifest attributes for single-machine and Docker prediction.

### 4.3 Configure AWS Credentials & Stage Inputs in S3

Configure temporary session credentials from AWS Academy Learner Lab (`AWS Details -> AWS CLI`) and upload the datasets and thin training JAR to S3:

```bash
mkdir -p ~/.aws
cat << 'EOF' > ~/.aws/credentials
[default]
aws_access_key_id=<YOUR_ACCESS_KEY_ID>
aws_secret_access_key=<YOUR_SECRET_ACCESS_KEY>
aws_session_token=<YOUR_SESSION_TOKEN>
EOF
chmod 600 ~/.aws/credentials

export BUCKET_NAME="<BUCKET_NAME>"
aws s3 mb s3://$BUCKET_NAME --region us-east-1

aws s3 cp data/TrainingDataset.csv s3://$BUCKET_NAME/input/TrainingDataset.csv
aws s3 cp data/ValidationDataset.csv s3://$BUCKET_NAME/input/ValidationDataset.csv
aws s3 cp target/original-energy-prediction.jar s3://$BUCKET_NAME/jars/train-energy.jar
```

## 5. Parallel Model Training on 4 EC2 Instances (Amazon EMR)

### 5.1 Launch 4-Node EMR Spark Cluster

1. In the AWS Console, navigate to **Amazon EMR -> Clusters -> Create cluster**.
2. **EMR Release & Bundle:** Select **EMR 7.x** (Apache Spark 3.5.x, Java 17) with the **Spark** application bundle.
3. **Hardware (Uniform instance groups):** Choose `m4.large` (2 vCPU, 8 GiB RAM) for **Primary** and **Core**.
4. **Cluster Scaling & Provisioning:** Set **Primary = 1** and **Core = 3** (0 Task nodes) for **4 EC2 instances total**.
5. **Security & IAM Roles:** Select your EC2 SSH key pair, set Service Role to `EMR_DefaultRole`, and set EC2 Instance Profile to `EMR_EC2_DefaultRole`.
6. Once the cluster status reaches **Waiting**, allow inbound SSH (TCP 22) on the Primary node security group (`ElasticMapReduce-master`).

### 5.2 Submit Distributed Training Job Across YARN

SSH into the EMR Primary node, pull `train-energy.jar` from S3, and submit `TrainModel` in YARN `cluster` mode (placing the driver on a Core worker node to avoid Primary node memory pressure, and disabling dynamic allocation so YARN schedules deterministic executors across the 3 Core nodes):

```bash
ssh -i ~/.ssh/your-key.pem hadoop@<EMR-PRIMARY-PUBLIC-DNS>
aws s3 cp s3://project2-jjs/jars/train-energy.jar ~/train-energy.jar

spark-submit \
  --master yarn \
  --deploy-mode cluster \
  --conf spark.dynamicAllocation.enabled=false \
  --conf spark.eventLog.enabled=false \
  --conf spark.network.timeout=300s \
  --driver-memory 1G \
  --num-executors 3 \
  --executor-cores 1 \
  --executor-memory 1536m \
  --class com.njit.cs643.TrainModel \
  ~/train-energy.jar \
  s3://<BUCKET_NAME>/input/TrainingDataset.csv \
  s3://<BUCKET_NAME>/input/ValidationDataset.csv \
  s3://<BUCKET_NAME>/output/saved-model
```

### 5.3 Inspect EMR Driver Logs & Model Selection Results

Retrieve the aggregated stdout logs from the ApplicationMaster container and confirm the winning `PipelineModel` was written to S3:

```bash
yarn logs -applicationId <APPLICATION_ID> -am 1 -log_files stdout | grep -v '\[gc'
aws s3 ls s3://<BUCKET_NAME>/output/saved-model/
```

**Verified 4-Node EMR Benchmark Results (8 Partitions, 800 Train / 200 Validation Rows):**

| Candidate Spark MLlib Pipeline | Train RMSE | Validation RMSE | Validation $R^2$ |
| :--- | :---: | :---: | :---: |
| **OLS LinearRegression (`regParam=0.0`, `solver=normal`)** | **0.013645** | **0.013731** | **1.000000** |
| Ridge LinearRegression (`regParam=0.01`, L2) | 0.017906 | 0.018572 | 1.000000 |
| ElasticNet LinearRegression (`regParam=0.1`, `alpha=0.5`) | 0.199819 | 0.194545 | 1.000000 |
| RandomForestRegressor (`numTrees=100`, `maxDepth=10`) | 74.675943 | 162.306310 | 0.967649 |
| GBTRegressor (`maxIter=100`, `maxDepth=5`) | 34.949542 | 211.947142 | 0.944834 |

Terminate the EMR cluster once `saved-model` is confirmed in S3.

## 6. Running Prediction on a Single EC2 Instance

### 6.1 Prediction WITHOUT Docker

On the single Ubuntu EC2 instance, sync the trained model from S3 (or use `./saved-model` directly from the repository) and run the standalone Uber-JAR with the local test CSV path as the command-line argument:

```bash
cd ~/Project2EnergyConsumption
rm -rf saved-model && mkdir -p saved-model
aws s3 cp --recursive s3://<BUCKET_NAME>/output/saved-model ./saved-model

java -jar target/energy-prediction.jar $(pwd)/data/ValidationDataset.csv
```

Expected console summary:

```text
==================================================================
Total Test Records Evaluated     : 200
R-Squared (R2)                   : 1.000000
Root Mean Squared Error (RMSE)   : 0.013731
==================================================================
```

### 6.2 Prediction WITH Docker (Build, Test, and Push)

To rebuild the Docker image locally from `target/energy-prediction.jar` and `saved-model/`, verify it against a local dataset, and push to Docker Hub:

```bash
cd ~/Project2EnergyConsumption
docker build -t jjs888/energy-predictor:latest .

sudo docker run --rm \
  -v $(pwd)/data:/data \
  jjs888/energy-predictor:latest \
  /data/ValidationDataset.csv

docker login
docker push jjs888/energy-predictor:latest
```
