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

def relativeL2Error(x, y):
    diff = torch.sum((x - y) ** 2)
    ynorm = torch.sum(y ** 2)

    diff = torch.sqrt(diff) / (torch.sqrt(ynorm) + 1e-18)
    return diff.item()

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
        dy.append(torch.autograd.grad(y[..., i], x, grad_outputs=z, create_graph=create_graph, retain_graph=True)[0])
    shape = np.array([N, Ny])[2-len(y.size()):]
    shape = list(shape) if keepdim else list(shape[shape > 1])
    return torch.cat(dy, dim=-1).view(shape + [Nx])

def computeDataLoss(X_data, y, net, device = 'cuda', reduction = 'mean'):
    net.to(device)
    pred = net(X_data.to(device))
    y = y.to(device)
    mse_h = torch.nn.MSELoss(reduction=reduction)(pred[...,0], y[...,0])
    mse_u = torch.nn.MSELoss(reduction=reduction)(pred[...,1], y[...,1])
    mse_v = torch.nn.MSELoss(reduction=reduction)(pred[...,2], y[...,2])
    return mse_h , mse_u , mse_v

def computeSWELoss(X_pde, net, device = 'cuda', reduction = 'none', scaler_coeffs = dict()):
    if not X_pde.requires_grad:
        X_pde.requires_grad_(True)

    net.to(device)
    output = net(X_pde.to(device))
            
    ## Attention! All tensors should be in the same shape [N, 1]
    u , v , h = output[:,1].clone().reshape(-1,1) , output[:,2].clone().reshape(-1,1) , output[:,0].clone().reshape(-1,1)
    u_g = grad(output[:,1].reshape(-1,1), X_pde)
    v_g = grad(output[:,2].reshape(-1,1), X_pde)
    h_g = grad(output[:,0].reshape(-1,1), X_pde)

    u_x , u_y , u_t = u_g[:,0].reshape(-1,1) , u_g[:,1].reshape(-1,1) , u_g[:,2].reshape(-1,1)
    v_x , v_y , v_t = v_g[:,0].reshape(-1,1) , v_g[:,1].reshape(-1,1) , v_g[:,2].reshape(-1,1)
    h_x , h_y , h_t = h_g[:,0].reshape(-1,1) , h_g[:,1].reshape(-1,1) , h_g[:,2].reshape(-1,1)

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
        D = scaler_coeffs['D']
        T = scaler_coeffs['T']
        
        E1 = T*L*h_t + D*(U*L*uh_x + V*L*vh_y + H*U*u_x+ H*V*v_y)
        E2 = T*(U*H*u_t + U*L*uh_t) + D*(L*U*U*uuh_x+ H*U*U*uu_x+ g*H*L*h_x+ (g*L*L/2)*hh_x + L*U*V*uvh_y+ U*V*H*uv_y)
        E3 = T*(V*H*v_t + V*L*vh_t) + D*(L*V*V*vvh_y+ H*V*V*vv_y+ g*H*L*h_y+ (g*L*L/2)*hh_y + L*U*V*uvh_x+ U*V*H*uv_x)

        E1_g = grad(E1.reshape(-1,1), X_pde)
        E2_g = grad(E2.reshape(-1,1), X_pde)
        E3_g = grad(E3.reshape(-1,1), X_pde)

        E1_x , E1_y, E1_t = D * E1_g[:,0].reshape(-1,1) , D * E1_g[:,1].reshape(-1,1) , T * E1_g[:,2].reshape(-1,1)
        E2_x , E2_y, E2_t = D * E2_g[:,0].reshape(-1,1) , D * E2_g[:,1].reshape(-1,1) , T * E2_g[:,2].reshape(-1,1)
        E3_x , E3_y, E3_t = D * E3_g[:,0].reshape(-1,1) , D * E3_g[:,1].reshape(-1,1) , T * E3_g[:,2].reshape(-1,1)

    else:
        E1 = h_t + uh_x + vh_y
        E2 = uh_t + uuh_x + (g/2) * hh_x + uvh_y
        E3 = vh_t + uvh_x + vvh_y + (g/2) * hh_y
    
        E1_g = grad(E1.reshape(-1,1), X_pde)
        E2_g = grad(E2.reshape(-1,1), X_pde)
        E3_g = grad(E3.reshape(-1,1), X_pde)

        E1_x , E1_y, E1_t = E1_g[:,0].reshape(-1,1) , E1_g[:,1].reshape(-1,1) , E1_g[:,2].reshape(-1,1)
        E2_x , E2_y, E2_t = E2_g[:,0].reshape(-1,1) , E2_g[:,1].reshape(-1,1) , E2_g[:,2].reshape(-1,1)
        E3_x , E3_y, E3_t = E3_g[:,0].reshape(-1,1) , E3_g[:,1].reshape(-1,1) , E3_g[:,2].reshape(-1,1)

    
    f_ = torch.zeros(E1_x.shape, device=E1_x.device, dtype=E1_x.dtype)

    mse_reg_r1 = torch.nn.MSELoss(reduction=reduction)(E1_x, f_) + torch.nn.MSELoss(reduction=reduction)(E1_y, f_) + torch.nn.MSELoss(reduction=reduction)(E1_t, f_)
    mse_reg_r2 = torch.nn.MSELoss(reduction=reduction)(E2_x, f_) + torch.nn.MSELoss(reduction=reduction)(E2_y, f_) + torch.nn.MSELoss(reduction=reduction)(E2_t, f_)
    mse_reg_r3 = torch.nn.MSELoss(reduction=reduction)(E3_x, f_) + torch.nn.MSELoss(reduction=reduction)(E3_y, f_) + torch.nn.MSELoss(reduction=reduction)(E3_t, f_)
    

    return mse_reg_r1 , mse_reg_r2 , mse_reg_r3

def computeBoundaryLoss(X_boundary, net, device = 'cuda', reduction = 'none'):
    '''
    X_boundary: Tensor, [b, coordinates, 4]
    0: left boundary
    1: right_boundary
    2: bottom_boundary
    3: top_boundary
    '''
    if not X_boundary.requires_grad:
        X_boundary.requires_grad_(True)
    
    net.to(device)
    mse_lr = torch.nn.MSELoss(reduction=reduction)(net(X_boundary[...,0].to(device)), net(X_boundary[...,1].to(device)))
    mse_bt = torch.nn.MSELoss(reduction=reduction)(net(X_boundary[...,2].to(device)), net(X_boundary[...,3].to(device)))

    return mse_lr.mean(dim=1).reshape(-1,1) , mse_bt.mean(dim=1).reshape(-1,1)

def computeRegLoss(X_reg, net, device = 'cuda', reduction = 'none', scaler_coeffs = dict()):
    if not X_reg.requires_grad:
        X_reg.requires_grad_(True)

    net.to(device)
    output = net(X_reg.to(device))
            
    ## Attention! All tensors should be in the same shape [N, 1]
    u , v , h = output[:,1].clone().reshape(-1,1) , output[:,2].clone().reshape(-1,1) , output[:,0].clone().reshape(-1,1)
    u_g = grad(output[:,1].reshape(-1,1), X_reg)
    v_g = grad(output[:,2].reshape(-1,1), X_reg)
    h_g = grad(output[:,0].reshape(-1,1), X_reg)

    u_x , u_y , u_t = u_g[:,0].reshape(-1,1) , u_g[:,1].reshape(-1,1) , u_g[:,2].reshape(-1,1)
    v_x , v_y , v_t = v_g[:,0].reshape(-1,1) , v_g[:,1].reshape(-1,1) , v_g[:,2].reshape(-1,1)
    h_x , h_y , h_t = h_g[:,0].reshape(-1,1) , h_g[:,1].reshape(-1,1) , h_g[:,2].reshape(-1,1)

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
        D = scaler_coeffs['D']
        T = scaler_coeffs['T']
        
        E1 = T*L*h_t + D*(U*L*uh_x + V*L*vh_y + H*U*u_x+ H*V*v_y)
        E2 = T*(U*H*u_t + U*L*uh_t) + D*(L*U*U*uuh_x+ H*U*U*uu_x+ g*H*L*h_x+ (g*L*L/2)*hh_x + L*U*V*uvh_y+ U*V*H*uv_y)
        E3 = T*(V*H*v_t + V*L*vh_t) + D*(L*V*V*vvh_y+ H*V*V*vv_y+ g*H*L*h_y+ (g*L*L/2)*hh_y + L*U*V*uvh_x+ U*V*H*uv_x)

    else:
        E1 = h_t + uh_x + vh_y
        E2 = uh_t + uuh_x + (g/2) * hh_x + uvh_y
        E3 = vh_t + uvh_x + vvh_y + (g/2) * hh_y
    
    f_ = torch.zeros(E1.shape, device=E1.device, dtype=E1.dtype)

    mse_r1 = torch.nn.MSELoss(reduction=reduction)(E1, f_)
    mse_r2 = torch.nn.MSELoss(reduction=reduction)(E2, f_)
    mse_r3 = torch.nn.MSELoss(reduction=reduction)(E3, f_)

    return mse_r1 , mse_r2 , mse_r3

def train(net, dataset: SWEData, optimizer, scheduler, init_weights: dict, 
          pi_nums = {'pde': 0, 'boundary': 0}, device = 'cuda', 
          save_log = True, save_model = True, iterations = 10000):
    
    cur_datetime = datetime.now()
    date_str = '{:0>2d}{:0>2d}'.format(cur_datetime.month, cur_datetime.day)
    time_str = cur_datetime.strftime('%H%M')    

    tlist = dataset.tlist
    tlen = len(tlist)

    if save_model:
        model_save_path = './models/' + date_str + '_' + time_str
        if os.path.exists(model_save_path) == False:
            os.makedirs(model_save_path)
            
    if save_log:
        ## Tensorboard
        writer = SummaryWriter('runs/'+ date_str + '_' + time_str)        

        ## add images of groundtruth
        X_test , y_test = dataset.X_test, dataset.y_test
        
        if dataset.scaler_coeffs:
            y_test = dataset.de_normalize(y_test)

        for t in [0, tlen // 2, -1]:
            t0 = tlist[t]
            y0 = y_test.reshape(tlen,128,128,-1)[t,:,:,0]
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
            
            y0 = y_test.reshape(tlen,128,128,-1)[t,:,:,1]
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
            
            y0 = y_test.reshape(tlen,128,128,-1)[t,:,:,2]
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
    

    weights = init_weights.copy()    
    lowest_error = 1.0
    
    for itr in tqdm(range(iterations + 1)):
        torch.cuda.empty_cache()
        net.train()
        device = 'cuda'
        net.to(device)
        
        losses = {}
        
        ## data loss
        mse_h , mse_u , mse_v = computeDataLoss(dataset.X_train, dataset.y_train, net)
        msedata = (mse_h + mse_u + mse_v) / 3
        losses['data'] = msedata
        
        ## pde loss
        if pi_nums.get('pde', 0) != 0:
            randXY = torch.rand(pi_nums['pde']*tlen, 2)
            randT = torch.rand(pi_nums['pde']*tlen, 1) * (float(tlist[-1]) - float(tlist[0])) + float(tlist[0])
            X_pde = torch.concatenate((randXY, randT), dim=1).float().to(device)
            if dataset.scaler_coeffs:
                X_pde[...,0] = dataset.scaler_coeffs['D'] * X_pde[...,0] - 1.0
                X_pde[...,1] = dataset.scaler_coeffs['D'] * X_pde[...,1] - 1.0
                X_pde[...,2] = dataset.scaler_coeffs['T'] * (X_pde[...,2] - float(tlist[0])) - 1.0
            
            mse_r1 , mse_r2 , mse_r3 = computeSWELoss(X_pde, net, scaler_coeffs=dataset.scaler_coeffs)
            mse_reg_r1 , mse_reg_r2 , mse_reg_r3 = computeSWELoss(X_pde, net, scaler_coeffs=dataset.scaler_coeffs)
            
            losses['Mass'] = mse_r1.mean()
            losses['Momentum_x'] = mse_r2.mean()
            losses['Momentum_y'] = mse_r3.mean()
            losses['Reg1'] = mse_reg_r1.mean()
            losses['Reg2'] = mse_reg_r2.mean()
            losses['Reg3'] = mse_reg_r3.mean()
            
        ## boundary loss
        if pi_nums.get('boundary', 0) != 0:
            randXY_l = torch.rand(pi_nums['boundary']*tlen, 2)
            randXY_l[:, 0] = 0
            randXY_r = randXY_l.clone()
            randXY_r[:, 0] = 1
            randT_lr = torch.rand(pi_nums['boundary']*tlen, 1) * (float(tlist[-1]) - float(tlist[0])) + float(tlist[0])
            X_l = torch.concatenate((randXY_l, randT_lr), axis=1).float().unsqueeze(-1)
            X_r = torch.concatenate((randXY_r, randT_lr), axis=1).float().unsqueeze(-1)

            randXY_b = torch.rand(pi_nums['boundary']*tlen, 2)
            randXY_b[:, 1] = 0
            randXY_t = randXY_b.clone()
            randXY_t[:, 1] = 1
            randT_bt = torch.rand(pi_nums['boundary']*tlen, 1) * (float(tlist[-1]) - float(tlist[0])) + float(tlist[0])
            X_b = torch.concatenate((randXY_b, randT_bt), axis=1).float().unsqueeze(-1)
            X_t = torch.concatenate((randXY_t, randT_bt), axis=1).float().unsqueeze(-1)

            X_boundary = torch.concatenate((X_l, X_r, X_b, X_t), axis=-1)
            if dataset.scaler_coeffs:
                X_boundary[...,0,:] = X_boundary[...,0,:] * dataset.scaler_coeffs['D'] - 1.0
                X_boundary[...,1,:] = X_boundary[...,1,:] * dataset.scaler_coeffs['D'] - 1.0
                X_boundary[...,2,:] = (X_boundary[...,2,:] - float(tlist[0])) * dataset.scaler_coeffs['T'] - 1.0


            mse_lr , mse_bt = computeBoundaryLoss(X_boundary, net)
            
            losses['Boundary'] = mse_lr.mean() + mse_bt.mean()
        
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
                writer.add_scalars('Loss/PDE', {'MSEr1': mse_r1.mean().item(), 'MSEr2': mse_r2.mean().item(), 'MSEr3': mse_r3.mean().item()}, itr)
                writer.add_scalars('Loss/Reg', {'Reg1': mse_reg_r1.mean().item(), 'Reg2': mse_reg_r2.mean().item(), 'Reg3': mse_reg_r3.mean().item()}, itr)

            if pi_nums.get('boundary', 0) != 0:
                writer.add_scalars('Loss/Boundary', {'Left-Right': mse_lr.mean().item(), 'Bottom-Top': mse_bt.mean().item()}, itr)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if scheduler:
            scheduler.step()
        
        if itr % 50 == 0:
            net.eval()
            with torch.no_grad():
                X_test , y_test = dataset.X_test, dataset.y_test
                pred = net(X_test.to(device))
                y_test_eval = y_test.clone()
                if dataset.scaler_coeffs:
                    y_test_eval[...,1] = y_test_eval[...,1] / dataset.scaler_coeffs['U']
                    y_test_eval[...,2] = y_test_eval[...,2] / dataset.scaler_coeffs['V']
                    y_test_eval[...,0] = (y_test_eval[...,0] - dataset.scaler_coeffs['H']) / dataset.scaler_coeffs['L']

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
                    print(f'Iteration {itr} | {iterations}: PDE Losses: MSEr1={mse_r1.mean().item():.6f}, MSEr2={mse_r2.mean().item():.6f}, MSEr3={mse_r3.mean().item():.8f}')
                if pi_nums.get('boundary', 0) != 0:
                    print(f'Iteration {itr} | {iterations}: Boundary Losses: Left-Right={mse_lr.mean().item():.6f}, Bottom-Top={mse_bt.mean().item():.6f}')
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
                        pred = dataset.de_normalize(pred) if dataset.scaler_coeffs else pred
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
        'Boundary': 0.1,
        'Reg1':0.01,
        'Reg2':0.01,
        'Reg3':0.01
    }
    
    dataset = SWEData(tlist, train_data='./data/SWE_8_0002.h5', test_data='./data/SWE_128_0002.h5')
    net = ln.nn.FNN(size, activation)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10000, gamma=0.9)
    
    train(net, dataset, optimizer, scheduler, init_weights, 
          pi_nums = physics_points, device = 'cuda', 
          save_log = True, save_model = True, iterations = iterations)