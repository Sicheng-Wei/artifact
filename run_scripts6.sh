for seed in 0 1 2 3 4
  do
    for byznum in 0 2 4 6 8 10 12
    do
        python3 experiments-1p.py --model='simple-cnn' \
          --dataset=fmnist \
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
          --logdir='./logs6/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'
    done
done


for seed in 0 1 2 3 4
  do
    for byznum in 0 2 4 6 8 10 12
    do
        python3 experiments-original.py --model='simple-cnn' \
          --dataset=fmnist \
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
          --logdir='./logs6/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'
    done
done

##three times 0.125 0.333 0.2
for seed in 0 1 2 3 4
  do
    for byznum in 0 2 4 6 8 10 12
    do
        python3 experiments-original_dp1.py --model='simple-cnn' \
          --dataset=fmnist \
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
          --logdir='./logs6/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'
    done
done

for seed in 0 1 2 3 4
  do
    for byznum in 0 2 4 6 8 10 12
    do
        python3 experiments-original_dp2.py --model='simple-cnn' \
          --dataset=fmnist \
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
          --logdir='./logs6/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'
    done
done


for seed in 0 1 2 3 4
  do
    for byznum in 0 2 4 6 8 10 12
    do
        python3 experiments-original_dp3.py --model='simple-cnn' \
          --dataset=fmnist \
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
          --logdir='./logs6/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'
    done
done

##about 80days
