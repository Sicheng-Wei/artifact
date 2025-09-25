for seed in 0 1 2 3 4
  do
    for byznum in 0 1 2 3
    do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=fmnist \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=10 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs3/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'

    done
done



for seed in 0 1 2 3 4
  do
    for byznum in 0 1 2 3 4 5 6
    do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=fmnist \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=20 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs3/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'

    done
done


for seed in 0 1 2 3 4
  do
    for byznum in 0 1 2 3 4 5 6
    do
        python3 experiments-mp.py --model='simple-cnn' \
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
          --logdir='./logs3/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'

    done
done


for seed in 0 1 2 3 4
  do
    for byznum in 0 4 8 12 16 20 24
    do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=fmnist \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=80 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs3/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'

    done
done

for seed in 0 1 2 3 4
  do
    for byznum in 0 4 8 12 16 20 24
    do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=fmnist \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=160 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs3/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'

    done
done

for seed in 0 1 2 3 4
  do
    for byznum in 0 4 8 12 16 20 24
    do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=fmnist \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=320 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs3/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'

    done
done

for seed in 0 1 2 3 4
  do
    for byznum in 0 4 8 12 16 20 24
    do
        python3 experiments-mp.py --model='simple-cnn' \
          --dataset=fmnist \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=10 \
          --n_parties=640 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs3/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'

    done
done

###about 50days
