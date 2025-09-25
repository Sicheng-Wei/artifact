for seed in 0 1 2 3 4
  do
  for dataset in fmnist
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for byzmethod in  SignFlipping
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
          --partition=noniid-labeldir \
          --beta=0.1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs_noniid/' \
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
  for dataset in fmnist
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for byzmethod in  SignFlipping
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
          --partition=noniid-labeldir \
          --beta=0.3 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs_noniid/' \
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
  for dataset in fmnist
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for byzmethod in  SignFlipping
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
          --partition=noniid-labeldir \
          --beta=0.5 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs_noniid/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod=$byzmethod \
          --protectmethod='cosine'
      done
    done
  done
done

