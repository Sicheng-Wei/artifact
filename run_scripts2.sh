for seed in 0 1 2 3 4
  do
    for byznum in 0 2 4 6 8 10 12
    do
        python3 experiments-mp.py --model='vgg-9' \
          --dataset=cifar10 \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=80 \
          --n_parties=40 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs2/' \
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
        python3 experiments-mp.py --model='resnet18' \
          --dataset=cifar10 \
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
          --logdir='./logs2/' \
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
        python3 experiments-1p.py --model='vgg-9' \
          --dataset=cifar10 \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=80 \
          --n_parties=40 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs2/' \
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
        python3 experiments-1p.py --model='resnet18' \
          --dataset=cifar10 \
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
          --logdir='./logs2/' \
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
        python3 experiments-original.py --model='vgg-9' \
          --dataset=cifar10 \
          --alg=fedavg \
          --lr=0.01 \
          --batch-size=64 \
          --epochs=80 \
          --n_parties=40 \
          --rho=0.9 \
          --mu=0.01 \
          --comm_round=100 \
          --partition=homo \
          --beta=1 \
          --device='cuda:0' \
          --datadir='./data/' \
          --logdir='./logs2/' \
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
        python3 experiments-original.py --model='resnet18' \
          --dataset=cifar10 \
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
          --logdir='./logs2/' \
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
          --dataset=cifar10 \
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
          --logdir='./logs2/' \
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
        python3 experiments-1p.py --model='simple-cnn' \
          --dataset=cifar10 \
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
          --logdir='./logs2/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod='cosine'
    done
done

###about 2160 days
