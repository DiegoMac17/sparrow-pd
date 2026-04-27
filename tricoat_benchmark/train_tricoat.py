import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from models_tricoat import multi_attn_cls
from utils_tricoat  import compute_auc, SaveBestModel


def train(train_loader, val_loader, output_dir, config):
    # GPU settings
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
    config['device'] = device

    # Define model
    model = multi_attn_cls(config)
    
    # GPU settings
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()     

    train_losses = []
    val_losses = []
    train_aucs = []
    val_aucs = []

    # save_best_model = SaveBestModel()

    # Training loop
    max_epochs = int(config.get("epochs", 50))
    for epoch in range(1, max_epochs + 1): 
        model.train()
        sum_loss = 0.
        auc_avg = 0. 
        sum_loss_aux_clin = 0.
        sum_loss_aux_gen = 0.
        auc_avg_aux_clin = 0.
        auc_avg_aux_gen = 0.


        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()

            patients, labels = batch
            clinical, cog, demo, gen, img = patients['Clinical'].to(device), patients['Cognitive'].to(device), patients['Demographic'].to(device), patients['Genetics'].to(device).long(), patients['Imaging'].to(device)
            labels = labels.to(device).long()
            clinical = torch.cat((clinical, cog, demo), dim=1)  # Concatenate clinical features

            # severity_score, clin_aux, gen_aux  = model(clinical, img, gen, None)
            severity_score  = model(clinical, img, gen, None)

            loss_joint = criterion(severity_score, labels)
            # Uncomment the following lines if auxiliary losses are needed
            # loss_joint = criterion(severity_score, labels)
            # loss_aux_clin = criterion(clin_aux, labels)
            # loss_aux_gen = criterion(gen_aux, labels)
            # auc_avg += compute_auc(torch.exp(F.log_softmax(severity_score,dim=1)).detach().cpu().numpy(), labels.detach().cpu().numpy())
            train_loss = loss_joint #+ config['alpha'] * loss_aux_clin + config['beta'] * loss_aux_gen
            sum_loss += train_loss.item()
    
            train_loss.backward()
            optimizer.step()        


        # loss and auc per epoch
        sum_loss /= (batch_idx+1)
        # auc_avg /= (batch_idx+1)

        sum_loss_aux_clin /= (batch_idx+1)
        sum_loss_aux_gen /= (batch_idx+1)
        # auc_avg_aux_clin /= (batch_idx+1)
        # auc_avg_aux_gen /= (batch_idx+1)


        train_losses.append(sum_loss)
        train_aucs.append(auc_avg)

        # Validation loss
        val_loss = 0.0
        val_steps = 0
        val_auc = 0.
        val_loss_aux_clin = 0.
        val_loss_aux_gen = 0.
        val_auc_aux_clin = 0.
        val_auc_aux_gen = 0.
        # bring models to evaluation mode
        model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader, 0):

                patients, labels = batch
                clinical, cog, demo, gen, img = patients['Clinical'].to(device), patients['Cognitive'].to(device), patients['Demographic'].to(device), patients['Genetics'].to(device).long(), patients['Imaging'].to(device)
                labels = labels.to(device).long()
                clinical = torch.cat((clinical, cog, demo), dim=1)  # Concatenate clinical features

                # severity_score, clin_aux, gen_aux  = model(clinical, img, gen, None)     
                severity_score  = model(clinical, img, gen, None)

                loss_joint = criterion(severity_score, labels)
                v_loss = loss_joint
                # Uncomment the following lines if auxiliary losses are needed
                # loss_aux_clin = criterion(clin_aux, labels)
                # loss_aux_gen = criterion(gen_aux, labels)
                # v_loss = loss_joint + config['alpha'] * loss_aux_clin + config['beta'] * loss_aux_gen
                # val_auc += compute_auc(torch.exp(F.log_softmax(severity_score,dim=1)).detach().cpu().numpy(), labels.detach().cpu().numpy())          
                val_loss += v_loss.item()

                # val_auc_aux_clin += compute_auc(torch.exp(F.log_softmax(clin_aux,dim=1)).detach().cpu().numpy(), labels.detach().cpu().numpy())
                # val_auc_aux_gen += compute_auc(torch.exp(F.log_softmax(gen_aux,dim=1)).detach().cpu().numpy(), labels.detach().cpu().numpy())
                # val_loss_aux_clin += loss_aux_clin.item()
                # val_loss_aux_gen += loss_aux_gen.item()  
                val_steps += 1  


        print(f"Epoch {epoch}: Train Loss: {sum_loss:.4f}, Val Loss: {val_loss / val_steps:.4f}")
    return model

 