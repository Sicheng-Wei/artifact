for seed in 0 1 2 3 4
  do
    for byznum in 0 2 4 6 8 10 12
    do
      for protectmethod in  euclidean mean #cosine no need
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
          --logdir='./logs4/' \
          --noise=0 \
          --init_seed=$seed \
          --byznum=$byznum \
          --byzmethod='LabelFlipping' \
          --protectmethod=$protectmethod
      done
  done
done

###50 days
