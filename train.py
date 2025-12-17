import numpy as np
import math
import torch
import matplotlib.pyplot as plt
from datetime import datetime
import os
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter


import learner as ln
from dataloader import SWEData

def selfAdaptWeights(net , losses, prev_weights, alpha=0.9):
    '''
    weights decided by gradients of losses
    '''
    grads = {}
    sum_grads = 0.0
    for key in losses.keys():
        loss = losses[key]
        net.zero_grad()
        loss.backward(retain_graph=True)
        norms = 0
        for param in net.parameters():
            if param.grad is not None:
                norms += torch.norm(param.grad, 2).item() ** 2
        grads[key] = math.sqrt(norms)
        sum_grads += grads[key]
    
    new_weights = {}
    for key in grads.keys():
        new_weights[key] = alpha * prev_weights[key] + (1 - alpha) * sum_grads / (grads[key] + 1e-8)
    
    return new_weights

def mse(x, y):
    return torch.nn.MSELoss()(x, y)

def relativeL2Error(x, y):
    diff = torch.sum((x - y) ** 2)
    ynorm = torch.sum(y ** 2)

    diff = torch.sqrt(diff) / (torch.sqrt(ynorm) + 1e-18)
    return diff.item()

# def normalize(y):
#     H = 1.0
#     L = y[...,-1].std().item()
#     V = (y[...,-3].std().item() + y[...,-2].std().item()) / 2.0
#     y_normalized = torch.zeros_like(y)
#     y_normalized[...,-1] = (y[...,-1] - H) / L
#     y_normalized[...,-3] = y[...,-3] / V
#     y_normalized[...,-2] = y[...,-2] / V
#     scaler_coeffs = {'H': H, 'L': L, 'V': V}
#     return y_normalized, scaler_coeffs

def normalize(y):
    H = 1.0
    L = y[...,0].std().item()
    U = y[...,1].std().item()
    V = y[...,2].std().item()
    y_normalized = torch.zeros_like(y)
    y_normalized[...,0] = (y[...,0] - H) / L
    y_normalized[...,1] = y[...,1] / U
    y_normalized[...,2] = y[...,2] / V
    scaler_coeffs = {'H': H, 'L': L, 'U':U, 'V': V}
    return y_normalized, scaler_coeffs

def de_normalize(output, scaler_coeffs):
    H = scaler_coeffs['H']
    L = scaler_coeffs['L']
    U = scaler_coeffs['U']
    V = scaler_coeffs['V']
    output_denormalized = torch.zeros_like(output)
    output_denormalized[...,0] = output[...,0] * L + H
    output_denormalized[...,1] = output[...,1] * U
    output_denormalized[...,2] = output[...,2] * V
    return output_denormalized

def grad(y, x, create_graph=True, keepdim=False):
    '''
    y: [N, Ny] or [Ny]
    x: [N, Nx] or [Nx]
    Return dy/dx ([N, Ny, Nx] or [Ny, Nx]).
    '''
    N = y.size(0) if len(y.size()) == 2 else 1
    Ny = y.size(-1)
    Nx = x.size(-1)
    z = torch.ones_like(y[..., 0])
    dy = []
    for i in range(Ny):
        dy.append(torch.autograd.grad(y[..., i], x, grad_outputs=z, create_graph=create_graph)[0])
    shape = np.array([N, Ny])[2-len(y.size()):]
    shape = list(shape) if keepdim else list(shape[shape > 1])
    return torch.cat(dy, dim=-1).view(shape + [Nx])

def train(net, dataset: SWEData, optimizer, scheduler, init_weights: dict, 
          pi_nums = {'pde': 0, 'boundary': 0}, tlist = None, data_normalization = False, device = 'cuda', 
          save_log = True, save_model = True, iterations = 10000):
    
    cur_datetime = datetime.now()
    date_str = '{:0>2d}{:0>2d}'.format(cur_datetime.month, cur_datetime.day)
    time_str = cur_datetime.strftime('%H%M')    

    if save_model:
        model_save_path = './models/' + date_str + '_' + time_str
        if os.path.exists(model_save_path) == False:
            os.makedirs(model_save_path)
            
    if save_log:
        ## Tensorboard
        writer = SummaryWriter('runs/'+ date_str + '_' + time_str)
        
        X_test , y_test = dataset.X_test, dataset.y_test
        tlen = len(X_test['test']) // (128*128)

        for t in [0, tlen // 2, -1]:
            t0 = tlist[t]
            y0 = y_test['test'].reshape(tlen,128,128,-1)[t,:,:,0]
            fig = plt.figure()
            plt.imshow(y0.numpy(), vmin=0.90, vmax=1.10)
            plt.colorbar()
            # x_plot = np.linspace(0,7, 8) * 64 + 31
            # y_plot = np.linspace(0,7, 8) * 64 + 31
            # x_plot = np.linspace(0,15, 16) * 32 + 15
            # y_plot = np.linspace(0,15, 16) * 32 + 15
            # coordinates_plot = np.array([[xi, yi] for xi in x_plot for yi in y_plot])
            # plt.scatter(coordinates_plot[:,0], coordinates_plot[:,1], color='none', edgecolors='black', marker='o', s=20)
            
            writer.add_figure('Height t={}/GroundTruth'.format(t0), fig)
            
            y0 = y_test['test'].reshape(tlen,128,128,-1)[t,:,:,1]
            fig = plt.figure()
            plt.imshow(y0.numpy(), vmin=-0.05, vmax=0.05)
            plt.colorbar()
            # x_plot = np.linspace(0,7, 8) * 64 + 31
            # y_plot = np.linspace(0,7, 8) * 64 + 31
            # x_plot = np.linspace(0,15, 16) * 32 + 15
            # y_plot = np.linspace(0,15, 16) * 32 + 15
            # coordinates_plot = np.array([[xi, yi] for xi in x_plot for yi in y_plot])
            # plt.scatter(coordinates_plot[:,0], coordinates_plot[:,1], color='none', edgecolors='black', marker='o', s=20)
            
            writer.add_figure('Ux t={}/GroundTruth'.format(t0), fig)
            
            y0 = y_test['test'].reshape(tlen,128,128,-1)[t,:,:,2]
            fig = plt.figure()
            plt.imshow(y0.numpy(), vmin=-0.05, vmax=0.08)
            plt.colorbar()
            # x_plot = np.linspace(0,7, 8) * 64 + 31
            # y_plot = np.linspace(0,7, 8) * 64 + 31
            # x_plot = np.linspace(0,15, 16) * 32 + 15
            # y_plot = np.linspace(0,15, 16) * 32 + 15
            # coordinates_plot = np.array([[xi, yi] for xi in x_plot for yi in y_plot])
            # plt.scatter(coordinates_plot[:,0], coordinates_plot[:,1], color='none', edgecolors='black', marker='o', s=20)
            
            writer.add_figure('Uy t={}/GroundTruth'.format(t0), fig)
    
    if data_normalization:
        y_train_data , scaler_coeffs = normalize(dataset.y_train['train'])
    else:
        y_train_data , scaler_coeffs= dataset.y_train['train'] , None
    
    y_train_data = y_train_data.to(device)

    weights = init_weights.copy()    
    lowest_error = 1.0
    
    for itr in tqdm(range(iterations + 1)):
        torch.cuda.empty_cache()
        net.train()
        device = 'cuda'
        net = net.to(device)
        
        losses = {}
        
        X_train = dataset.X_train
        output_data = net(X_train['train'].to(device))
        mse_h = mse(output_data[...,0], y_train_data[...,0])
        mse_u = mse(output_data[...,1], y_train_data[...,1])
        mse_v = mse(output_data[...,2], y_train_data[...,2])
        msedata = (mse_h + mse_u + mse_v) / 3
        # msedata = mse(net(X_train['train'].to(device)), y_train_data.to(device))
        losses['data'] = msedata
        
        if pi_nums.get('pde', 0) != 0:
        # if pi_nums.get('pde', None) is not None:
            # X_pde = X_train['pde'].to(device).requires_grad_(True)
            # randXY = np.random.rand(pi_nums['pde']*tlen, 2)*2*np.pi-np.pi
            # randT = np.random.rand(pi_nums['pde']*tlen, 1) * (float(tlist[-1]) - float(tlist[0])) + float(tlist[0])
            # X_pde = torch.from_numpy(np.concatenate((randXY, randT), axis=1)).float().to(device).requires_grad_(True)
            
            randXY = torch.rand(pi_nums['pde']*tlen, 2)
            randT = torch.rand(pi_nums['pde']*tlen, 1) * (float(tlist[-1]) - float(tlist[0])) + float(tlist[0])
            X_pde = torch.concatenate((randXY, randT), axis=1).float().to(device).requires_grad_(True)
            
            output = net(X_pde)
            u , v , h = output[:,1].clone().reshape(-1,1) , output[:,2].clone().reshape(-1,1) , output[:,0].clone().reshape(-1,1)
            u_g = grad(output[:,1].reshape(-1,1), X_pde)
            v_g = grad(output[:,2].reshape(-1,1), X_pde)
            h_g = grad(output[:,0].reshape(-1,1), X_pde)
            
            u_x , u_y , u_t = u_g[:,0] , u_g[:,1] , u_g[:,2]
            v_x , v_y , v_t = v_g[:,0] , v_g[:,1] , v_g[:,2]
            h_x , h_y , h_t = h_g[:,0] , h_g[:,1] , h_g[:,2]
            
            uh_x = u*h_x + h*u_x
            vh_y = v*h_y + h*v_y

            uh_t = u*h_t + h*u_t
            uu_x = 2*u*u_x
            hh_x = 2*h*h_x
            uuh_x = u*u*h_x + h*uu_x
            uv_y = u*v_y + v*u_y
            uvh_y = u*v*h_y + h*uv_y

            vh_t = v*h_t + h*v_t
            uv_x = u*v_x + v*u_x
            uvh_x = u*v*h_x + h*uv_x
            vv_y = 2*v*v_y
            vvh_y = v*v*h_y + h*vv_y
            hh_y = 2*h*h_y
            
            g = 0.5
            if scaler_coeffs:
                H = scaler_coeffs['H']
                L = scaler_coeffs['L']
                U = scaler_coeffs['U']
                V = scaler_coeffs['V']

                # E1 = h_t + uh_x + vh_y + (H/L) * (u_x + v_y)
                # E2 = (V**2) * (uh_t + uuh_x + (g/2) * (L/V**2) * hh_x + uvh_y + (H/L) * (u_t + uu_x + g * (L/V**2) * h_x + uv_y))
                # E3 = (V**2) * (vh_t + uvh_x + vvh_y + (g/2) * (T/V) * hh_y + (H/L) * (v_t + vv_y + g*(T/V)*h_y + uv_x))

                # E1 = L * h_t + V*L*(uh_x + vh_y) + H*V*(u_x+v_y)
                # E2 = V*H*u_t + V*L*uh_t + L*V*V*uuh_x+ H*V*V*uu_x+ g*H*L*h_x+ (g*L*L/2)*hh_x + L*V*V*uvh_y+ V*V*H*uv_y
                # E3 = V*H*v_t + V*L*vh_t + L*V*V*vvh_y+ H*V*V*vv_y+ g*H*L*h_y+ (g*L*L/2)*hh_y + L*V*V*uvh_x+ V*V*H*uv_x
                
                E1 = L * h_t + U*L*uh_x + V*L*vh_y + H*U*u_x+ H*V*v_y
                E2 = U*H*u_t + U*L*uh_t + L*U*U*uuh_x+ H*U*U*uu_x+ g*H*L*h_x+ (g*L*L/2)*hh_x + L*U*V*uvh_y+ U*V*H*uv_y
                E3 = V*H*v_t + V*L*vh_t + L*V*V*vvh_y+ H*V*V*vv_y+ g*H*L*h_y+ (g*L*L/2)*hh_y + L*U*V*uvh_x+ U*V*H*uv_x

            else:
                E1 = h_t + uh_x + vh_y
                E2 = uh_t + uuh_x + (g/2) * hh_x + uvh_y
                E3 = vh_t + uvh_x + vvh_y + (g/2) * hh_y

            f_ = torch.zeros(E1.shape, device=E1.device, dtype=E1.dtype)
            
            MSEr1 = mse(E1, f_)
            MSEr2 = mse(E2, f_)
            MSEr3 = mse(E3, f_)
            
            losses['Mass'] = MSEr1
            losses['Momentum_x'] = MSEr2
            losses['Momentum_y'] = MSEr3
            
            
        
        # if pi_nums.get('boundary', None) is not None:
        #     mselr = mse(net(X_train['boundary_left'].to(device)) , net(X_train['boundary_right'].to(device)))
        #     msebt = mse(net(X_train['boundary_bottom'].to(device)) , net(X_train['boundary_top'].to(device)))
        if pi_nums.get('boundary', 0) != 0:
            randXY_l = torch.rand(pi_nums['boundary']*tlen, 2)
            randXY_l[:, 0] = 0
            randXY_r = randXY_l.clone()
            randXY_r[:, 0] = 1
            randT_lr = torch.rand(pi_nums['boundary']*tlen, 1) * (float(tlist[-1]) - float(tlist[0])) + float(tlist[0])
            X_l = torch.concatenate((randXY_l, randT_lr), axis=1).float().requires_grad_(True)
            X_r = torch.concatenate((randXY_r, randT_lr), axis=1).float().requires_grad_(True)

            randXY_b = torch.rand(pi_nums['boundary']*tlen, 2)
            randXY_b[:, 1] = 0
            randXY_t = randXY_b.clone()
            randXY_t[:, 1] = 1
            randT_bt = torch.rand(pi_nums['boundary']*tlen, 1) * (float(tlist[-1]) - float(tlist[0])) + float(tlist[0])
            X_b = torch.concatenate((randXY_b, randT_bt), axis=1).float().requires_grad_(True)
            X_t = torch.concatenate((randXY_t, randT_bt), axis=1).float().requires_grad_(True)

            mselr = mse(net(X_l.to(device)) , net(X_r.to(device)))
            msebt = mse(net(X_b.to(device)) , net(X_t.to(device)))
            
            losses['Boundary'] = (mselr + msebt)
        
        # loss = msedata 1126_10
        # loss = 0.1 *MSEr1 + 0.1 * MSEr2 + 0.5 * MSEr3 + msedata
        # loss = 0.1 *MSEr1 + 0.1 * MSEr2 + 0.5 * MSEr3 + msedata Experiment 1126_01
        # loss = msedata + 0.1 * MSEr1 + 0.1 * MSEr2 + MSEr3
        # loss = msedata + 1 * MSEr1 + 1 * MSEr2 + 1 * MSEr3 + 0.1 * mselr + 0.1 * msebt
        # loss = msedata + 0.5 * mselr + 0.5 * msebt
        # loss = msedata
        
        
        
        
        # if itr > 0 and itr % 1000 == 0:
        #     weights = selfAdaptWeights(net, losses, weights, alpha=0.9)
        #     if save_log:
        #         writer.add_scalars('Weighted/weights', weights, itr)
        #         writer.add_scalars('Weighted/Losses', {key: weights[key] * losses[key].item() for key in losses.keys()}, itr)
                
        loss = sum([weights[key] * losses[key] for key in losses.keys()])
        
        if save_log:
            # writer.add_scalars('Weights of losses', weights, itr)
            
            writer.add_scalars('Loss/Total', {'total_loss': loss.item()}, itr)
            writer.add_scalars('Loss/Data', {'train': msedata.item()}, itr)
            writer.add_scalars('Loss/huv', {'h': mse_h.item(), 'u':mse_u.item(), 'v':mse_v.item()}, itr)
            
            if pi_nums.get('pde', 0) != 0:
                writer.add_scalars('Loss/PDE', {'MSEr1': MSEr1.item(), 'MSEr2': MSEr2.item(), 'MSEr3': MSEr3.item()}, itr)

            if pi_nums.get('boundary', 0) != 0:
                writer.add_scalars('Loss/Boundary', {'Left-Right': mselr.item(), 'Bottom-Top': msebt.item()}, itr)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if scheduler:
            scheduler.step()
        
        if itr % 50 == 0:
            net.eval()
            with torch.no_grad():
                X_test , y_test = dataset.X_test, dataset.y_test
                pred = net(X_test['test'].to(device))
                y_test_eval = y_test['test'].clone()
                if scaler_coeffs:
                    y_test_eval[...,1] = y_test_eval[...,1] / scaler_coeffs['U']
                    y_test_eval[...,2] = y_test_eval[...,2] / scaler_coeffs['V']
                    y_test_eval[...,0] = (y_test_eval[...,0] - scaler_coeffs['H']) / scaler_coeffs['L']

                # pred = de_normalize(pred, scaler_coeffs) if scaler_coeffs else pred
                # global error
                error_u = relativeL2Error(pred[...,1], y_test_eval[...,1].to(device))
                error_v = relativeL2Error(pred[...,2], y_test_eval[...,2].to(device))
                error_p = relativeL2Error(pred[...,0], y_test_eval[...,0].to(device))
                
                ## boundary error
                pred = pred.reshape(tlen,128,128,-1)
                pred_boundary = pred.clone()
                pred_boundary[:, 7:-7, 7:-7,:] = 0.0
                y_boundary = y_test_eval.reshape(tlen,128,128,-1).clone()
                y_boundary[:, 7:-7, 7:-7,:] = 0.0
                
                boundary_u = relativeL2Error(pred_boundary[...,1], y_boundary[...,1].to(device))
                boundary_v = relativeL2Error(pred_boundary[...,2], y_boundary[...,2].to(device))
                boundary_p = relativeL2Error(pred_boundary[...,0], y_boundary[...,0].to(device))
                
                print(f'Iteration {itr} | {iterations}: Data Loss={msedata.item():.6f}')
                if pi_nums.get('pde', 0) != 0:
                    print(f'Iteration {itr} | {iterations}: PDE Losses: MSEr1={MSEr1.item():.6f}, MSEr2={MSEr2.item():.6f}, MSEr3={MSEr3.item():.8f}')
                if pi_nums.get('boundary', 0) != 0:
                    print(f'Iteration {itr} | {iterations}: Boundary Losses: Left-Right={mselr.item():.6f}, Bottom-Top={msebt.item():.6f}')
                print(f'Iteration {itr} | {iterations}: Error_u={error_u:.6f}, Error_v={error_v:.6f}, Error_h={error_p:.6f}')
                print(f'Iteration {itr} | {iterations}: Boundary Error_u={boundary_u:.6f}, Boundary Error_v={boundary_v:.6f}, Boundary Error_h={boundary_p:.6f}')
                print('-'*50)
                
                if (error_u + error_v + error_p) / 3 < lowest_error and save_model:
                    lowest_error = (error_u + error_v + error_p) / 3
                    torch.save(net.state_dict(), os.path.join(model_save_path, 'best_model.pth'))
                
                if save_model and itr % 1000 == 0:
                    torch.save(net.state_dict(), os.path.join(model_save_path, 'model_{}.pth'.format(itr)))

                if save_log:
                    writer.add_scalars('Relative L2 Error/Test', {'u': error_u, 'v': error_v, 'h': error_p}, itr)
                    writer.add_scalars('Relative L2 Error/Test', {'avg': (error_u + error_v + error_p) / 3}, itr)
                    writer.add_scalars('Relative L2 Error/Test', {'boundary_u': boundary_u, 'boundary_v': boundary_v, 'boundary_h': boundary_p}, itr)
                    writer.add_scalars('Relative L2 Error/Test', {'boundary_avg': (boundary_u + boundary_v + boundary_p) / 3}, itr)
                    if itr % 1000 == 0:
                        pred = de_normalize(pred, scaler_coeffs) if scaler_coeffs else pred
                        pred = pred.reshape(tlen,128,128,-1).detach().cpu().numpy()
                        for t in [0, tlen // 2, -1]:
                            t0 = tlist[t]
                            y0 = pred[t,:,:,0]
                            fig = plt.figure()
                            plt.imshow(y0, vmin=0.90, vmax=1.10)
                            plt.colorbar()
                            x_plot = np.linspace(0,7, 8) * 16 + 7
                            y_plot = np.linspace(0,7, 8) * 16 + 7
                            
                            coordinates_plot = np.array([[xi, yi] for xi in x_plot for yi in y_plot])
                            plt.scatter(coordinates_plot[:,0], coordinates_plot[:,1], color='none', edgecolors='black', marker='o', s=20)
                            writer.add_figure('Height t={}/Prediction'.format(t0), fig, itr)
                            
                            y0 = pred[t,:,:,1]
                            fig = plt.figure()
                            plt.imshow(y0, vmin=-0.05, vmax=0.05)
                            plt.colorbar()
                            x_plot = np.linspace(0,7, 8) * 16 + 7
                            y_plot = np.linspace(0,7, 8) * 16 + 7

                            coordinates_plot = np.array([[xi, yi] for xi in x_plot for yi in y_plot])
                            plt.scatter(coordinates_plot[:,0], coordinates_plot[:,1], color='none', edgecolors='black', marker='o', s=20)
                            writer.add_figure('Ux t={}/Prediction'.format(t0), fig, itr)
                            
                            y0 = pred[t,:,:,2]
                            fig = plt.figure()
                            plt.imshow(y0, vmin=-0.05, vmax=0.08)
                            plt.colorbar()
                            x_plot = np.linspace(0,7, 8) * 16 + 7
                            y_plot = np.linspace(0,7, 8) * 16 + 7

                            coordinates_plot = np.array([[xi, yi] for xi in x_plot for yi in y_plot])
                            plt.scatter(coordinates_plot[:,0], coordinates_plot[:,1], color='none', edgecolors='black', marker='o', s=20)
                            writer.add_figure('Uy t={}/Prediction'.format(t0), fig, itr)
            
    if save_log:
        # writer.add_hparams({
        #     'lr': optimizer.param_groups[0]['lr'],
        #     'iterations': iterations,
        #     'physics points': pi_nums,
        #     'init_weights': init_weights,
        #     'time steps': tlist,
        #     'size': [3, 128, 256, 256, 256, 128, 3]
            
        # }, {
        #     'Relative L2 Error':{'avg': lowest_error, 'p': error_p, 'u':error_u, 'v':error_v}
        # })
        writer.close()
        
if __name__ == '__main__':
    physics_points = {'pde': 180, 'boundary': 10}
    tlist = ['0.900','0.910','0.920','0.930','0.940','0.950','0.960','0.970','0.980','0.990','1.000']
    
    size = [3, 128, 256, 256, 256, 128, 3]
    activation = 'tanh'
    lr = 5e-4
    iterations = 40000
    device = 'cuda'
    init_weights = {
        'data': 1.0,
        'Momentum_x': 0.5,
        'Momentum_y': 0.5,
        'Mass': 0.5,
        'Boundary': 0.1
    }
    
    dataset = SWEData({}, tlist, train_data='./data/SWE_8_0002.h5', test_data='./data/SWE_128_0002.h5')
    net = ln.nn.FNN(size, activation)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.9)
    
    train(net, dataset, optimizer, scheduler, init_weights, 
          pi_nums = physics_points, tlist = tlist, data_normalization=True, device = 'cuda', 
          save_log = True, save_model = True, iterations = iterations)