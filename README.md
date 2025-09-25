# Artifact

## Technical Report
CBRFL_TR.pdf in this repo.

## Environment Building

### Set up Docker's apt repository

Add Docker's official GPG key:

```
sudo apt-get update
sudo apt-get install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
```

Add the repository to Apt sources:

```
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
```

### Install the Docker packages

```
sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
``` 

### Config with the OpenFHE Official Docker

First pull the docker image

```
docker pull openfheorg/openfhe-docker
```
Download our code repo and unzip in your `/home`, then
```
docker run -it --rm --gpus all  -v /usr/local/cuda:/usr/local/cuda    -v  /home/CBRFL:/home/run  openfheorg/openfhe-docker  bash
```

Then install the following packages:
```
pip install numpy
pip install torch
pip install torchvision
pip install scikit-learn
pip install matplotlib
```

For the Jetson Xavier AGX Orin, you need to run the docker with the following codes:
```
sudo apt-get install -y qemu qemu-user-static
sudo docker run -it    -v  /home/CBRFL:/home/run  openfheorg/openfhe-docker  bash
```

## Usage

Bash run_scrpits(1-7).sh to get the **corresponding** experiment results of our paper. We recommend you have 16+cpus and 48G memory to run our sciprts.
```
run_scrpits1.sh produces results in logs1/ of table 1
run_scrpits2.sh produces results in logs2/ of table 2
run_scrpits3.sh produces results in logs3/ of figure 7a
run_scrpits4.sh produces results in logs4/ of figure 7b
run_scrpits5.sh produces results in logs5/ of figure 7c
run_scrpits6.sh produces results in logs6/ of figure 7d
run_scripts7.sh produces results in logs7/ of defense against hybrid attacks
run_scripts_dynamic.sh produces results in logs_dynamic/ of byzantine clients attack dynamically (experiment results shown in CBRFL_TR.pdf)
run_scripts_noniid.sh produces results in logs_noniid/ of non-iid setting (experiment results shown in CBRFL_TR.pdf)
```