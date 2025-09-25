import torch
import numpy as np
from openfhe import *

FheCore = {}

def next_power_of_two(n):
    power = 1
    while power < n: power <<= 1
    return power


def ckks_init(size,temp=0):
    try:
        return FheCore[size][0], FheCore[size][1]
    except KeyError:
        mult_depth = 1
        scale_mod_size = 50
        batch_size = next_power_of_two(size)
        parameters = CCParamsCKKSRNS()
        parameters.SetMultiplicativeDepth(mult_depth)
        parameters.SetScalingModSize(scale_mod_size)
        parameters.SetBatchSize(batch_size)
        cc = GenCryptoContext(parameters)
        cc.Enable(PKESchemeFeature.PKE)
        cc.Enable(PKESchemeFeature.KEYSWITCH)
        cc.Enable(PKESchemeFeature.LEVELEDSHE)
        print("The CKKS scheme is using ring dimension: " + str(cc.GetRingDimension()))
        keypair = cc.KeyGen()

        # if temp==1:
        #     cc.EvalMultKeyGen(keypair.secretKey,keypair.secretKey)
        # print(cc.EvalMultKeyGen(keypair.secretKey,keypair.secretKey))
        # print("===done")

        cc.EvalMultKeyGen(keypair.secretKey)

        cc.EvalRotateKeyGen(keypair.secretKey, [1, -2])
        FheCore[size] = [cc, keypair]
        return cc, keypair


def ckks_tnsr(param):
    # enc_para = param.copy()
    enc_para={} ####change vgg-9 simple-cnn
    for key, value in param.items():
        # print(key)
        # print(value.shape)
        if len(value.shape)>0:
            vlist = np.array(value.tolist())
            vflat = vlist.reshape(-1, vlist.shape[-1])
            cc, keypair = ckks_init(vlist.shape[-1])
            encflat = []
            for vec in vflat:
                ptv = cc.MakeCKKSPackedPlaintext(vec)
                enc = cc.Encrypt(keypair.publicKey, ptv)
                encflat.append(enc)
            #.reshape(vlist.shape[0:-1])
            enc_para[key] = [np.array(encflat), vlist.shape]
            # print(len(enc_para[key][0]))
    return enc_para


# def ckks_tndec(enc_para):
#     dec_para = {}
#     for key, value in enc_para.items():
#         encflat = value[0]
#         shape = value[1]
#         cc, keypairs = ckks_init(shape[-1])
#         decflat = []
#         for enc in encflat:
#             partials = []
#             for i in range(len(keypairs)):
#                 if i == 0:
#                     partials.append(cc.MultipartyDecryptLead([enc], keypairs[i].secretKey)[0])
#                 else:
#                     partials.append(cc.MultipartyDecryptMain([enc], keypairs[i].secretKey)[0])
#             dec = cc.MultipartyDecryptFusion(partials)
#             # print(dec.GetRealPackedValue())
#             decflat.append(dec.GetRealPackedValue()[0:shape[-1]])
#         dec = torch.from_numpy(np.array(decflat).reshape(shape))
#         dec_para[key] = dec
#     return dec_para
#


def ckks_tnsr_layer(value):
    vlist = np.array(value.tolist())
    vflat = vlist.reshape(-1, vlist.shape[-1])
    cc, keypair = ckks_init(vlist.shape[-1])
    encflat = []
    for vec in vflat:
        ptv = cc.MakeCKKSPackedPlaintext(vec)
        enc = cc.Encrypt(keypair.publicKey, ptv)
        encflat.append(enc)
    #.reshape(vlist.shape[0:-1])
    enc_para= [np.array(encflat), vlist.shape]
    return enc_para


def ckks_tndec_layer(value):
    # dec_para = {}
    # for key, value in enc_para.items():
    encflat = value[0]
    shape = value[1]
    cc, keypair = ckks_init(shape[-1])
    decflat = []
    for enc in encflat:
        # partials = []
        # for i in range(len(keypairs)):
        #     if i == 0:
        #         partials.append(cc.MultipartyDecryptLead([enc], keypairs[i].secretKey)[0])
        #     else:
        #         partials.append(cc.MultipartyDecryptMain([enc], keypairs[i].secretKey)[0])
        # dec = cc.MultipartyDecryptFusion(partials)
        # # print(dec.GetRealPackedValue())
        # decflat.append(dec.GetRealPackedValue()[0:shape[-1]])

        dec = cc.Decrypt(enc, keypair.secretKey)
        # print(dec.GetRealPackedValue())
        decflat.append(dec.GetRealPackedValue()[0:shape[-1]])
    dec = torch.from_numpy(np.array(decflat).reshape(shape))
    # dec_para[key] = dec
    return dec

def ckks_tndec(enc_para):
    dec_para = {}
    for key, value in enc_para.items():
        encflat = value[0]
        shape = value[1]
        cc, keypair = ckks_init(shape[-1])
        decflat = []
        for enc in encflat:
            dec = cc.Decrypt(enc, keypair.secretKey)
            # print(dec.GetRealPackedValue())
            decflat.append(dec.GetRealPackedValue()[0:shape[-1]])
        dec = torch.from_numpy(np.array(decflat).reshape(shape))
        dec_para[key] = dec
    return dec_para


# def ckks_tnsr(param):
#     enc_para = param.copy()
#     for key, value in param.items():
#         vlist = np.array(value.tolist())
#         vflat = vlist.reshape(-1, vlist.shape[-1])
#         cc, keypair = ckks_init(vlist.shape[-1])
#         encflat = []
#         for vec in vflat:
#             ptv = cc.MakeCKKSPackedPlaintext(vec)
#             enc = cc.Encrypt(keypair.publicKey, ptv)
#             encflat.append(enc)
#         #.reshape(vlist.shape[0:-1])
#         enc_para[key] = [np.array(encflat), vlist.shape]
#     return enc_para
#



def ckks_layer_mult(enc_layer, size, feq):
    cc, keypair = ckks_init(size)
    enc_copy = enc_layer.copy()
    for i in range(len(enc_copy)):
        enc_copy[i] = cc.EvalMult(enc_copy[i], feq)
    return enc_copy

def ckks_layer_add(enc_layer1, enc_layer2, size):
    cc, keypair = ckks_init(size)
    enc_copy = enc_layer1.copy()
    for i in range(len(enc_copy)):
        enc_copy[i] = cc.EvalAdd(enc_layer1[i], enc_layer2[i])
    return enc_copy


def ckks_layer_sub(enc_layer1, enc_layer2, size):
    cc, keypair = ckks_init(size)
    enc_copy = enc_layer1.copy()
    for i in range(len(enc_copy)):
        enc_copy[i] = cc.EvalSub(enc_layer1[i], enc_layer2[i])
    return enc_copy


def ckks_elementwise_mult(enc_layer1, enc_layer2, size):

    cc, keypair = ckks_init(size)
    enc_mul = enc_layer1.copy()

    for i in range(len(enc_layer1)):
        enc_mul[i] = cc.EvalMult(enc_layer1[i], enc_layer2[i])

    return enc_mul



