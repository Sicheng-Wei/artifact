for seed in 0 1 2 3 4
  do
  for dataset in fmnist mnist emnist
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for byzmethod in LabelFlipping SignFlipping
      do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=$dataset \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=40 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs1/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod=$byzmethod \
          --protectmethod='cosine'
      done
    done
  done
done


for seed in 0 1 2 3 4
  do
  for dataset in  cifar10  svhn
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for byzmethod in LabelFlipping SignFlipping
      do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=$dataset \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=40 \
          --n_parties=40 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs1/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod=$byzmethod \
          --protectmethod='cosine'
      done
    done
  done
done


for seed in 0 1 2 3 4
  do
  for dataset in fmnist mnist emnist
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for noise in 4 8 12
      do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=$dataset \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=40 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs1/' \
          --noise=$noise \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod=Noise \
          --protectmethod='cosine'
      done
    done
  done
done



for seed in 0 1 2 3 4
  do
  for dataset in  cifar10  svhn
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for noise in 4 8 12
      do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=$dataset \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=40 \
          --n_parties=40 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs1/' \
          --noise=$noise \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod=Noise \
          --protectmethod='cosine'
      done
    done
  done
done

###about 1920 days

