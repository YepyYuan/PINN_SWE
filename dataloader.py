import h5py
import torch
import numpy as np

import learner as ln

class SWEData(ln.Data):
    def __init__(self, tlist, normalize = True, train_data='./data/SWE_8_0001.h5', test_data='./data/SWE_128_0001.h5'):
        super(SWEData, self).__init__()
        self.tlist = tlist
        self.train_data = train_data
        self.test_data = test_data
        self.normalize = normalize
        self.scaler_coeffs = dict()
        self.__init_data()

    def generate(self, tlist: list, training = True, normalize = True):

        if training:
            f = h5py.File(self.train_data, 'r')

            XYT = np.zeros((0,3))
            UX = np.zeros((0,1))
            UY = np.zeros((0,1))
            P = np.zeros((0,1))

            #for key in f.keys():
            for key in tlist:
                time = float(key)
                XY = f[key][:,0:2]
                ux = f[key][:,3][:,None]
                uy = f[key][:,4][:,None]
                p  = f[key][:,2][:,None]
                XYT = np.concatenate((XYT, np.concatenate((XY, np.full((XY.shape[0],1), time)), axis=1)), axis=0)
                UX  = np.concatenate((UX, ux), axis=0)
                UY  = np.concatenate((UY, uy), axis=0)
                P   = np.concatenate((P, p), axis=0)

            if normalize:
                self.scaler_coeffs['H'] = 1.0
                self.scaler_coeffs['L'] = P.std()
                self.scaler_coeffs['U'] = UX.std()
                self.scaler_coeffs['V'] = UY.std()
                self.scaler_coeffs['D'] = 2.0
                self.scaler_coeffs['T'] = 2.0 / (float(tlist[-1]) - float(tlist[0]))

            X, y = torch.from_numpy(XYT).float() , torch.from_numpy(np.concatenate((P, UX, UY), axis=1)).float()

            if self.scaler_coeffs:
                X , y = self.normalize_(X, y)
            
            return X, y

        else:
            f = h5py.File(self.test_data, 'r')

            XYT = np.zeros((0,3))
            UX = np.zeros((0,1))
            UY = np.zeros((0,1))
            P = np.zeros((0,1))

            #for key in f.keys():
            for key in tlist:
                time = float(key)
                XY = f[key][:,0:2]
                ux = f[key][:,3][:,None]
                uy = f[key][:,4][:,None]
                p  = f[key][:,2][:,None]
                XYT = np.concatenate((XYT, np.concatenate((XY, np.full((XY.shape[0],1), time)), axis=1)), axis=0)
                UX  = np.concatenate((UX, ux), axis=0)
                UY  = np.concatenate((UY, uy), axis=0)
                P   = np.concatenate((P, p), axis=0)
            
            X, y = torch.from_numpy(XYT).float() , torch.from_numpy(np.concatenate((P, UX, UY), axis=1)).float()

            if self.scaler_coeffs:
                X , y = self.normalize_(X, y)
            
            return X, y
        
    def normalize_(self, X, y):
        H = self.scaler_coeffs['H']
        L = self.scaler_coeffs['L']
        U = self.scaler_coeffs['U']
        V = self.scaler_coeffs['V']
        D = self.scaler_coeffs['D']
        T = self.scaler_coeffs['T']

        X[...,0] = D * X[...,0] - 1.0
        X[...,1] = D * X[...,1] - 1.0
        X[...,2] = T * (X[...,2] - float(self.tlist[0])) - 1.0

        y[...,0] = (y[...,0] - H) / L
        y[...,1] = y[...,1] / U
        y[...,2] = y[...,2] / V

        return X, y
    
    def de_normalize(self, y):
        H = self.scaler_coeffs['H']
        L = self.scaler_coeffs['L']
        U = self.scaler_coeffs['U']
        V = self.scaler_coeffs['V']

        y[...,0] = y[...,0] * L + H
        y[...,1] = y[...,1] * U
        y[...,2] = y[...,2] * V

        return y
    

    def __init_data(self):
        self.X_train, self.y_train = self.generate(self.tlist, training=True, normalize=self.normalize)
        self.X_test, self.y_test = self.generate(self.tlist, training=False, normalize=self.normalize)