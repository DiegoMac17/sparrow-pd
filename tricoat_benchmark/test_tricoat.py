import os, torch
from utils_tricoat import compute_auc, evaluate_model


def test(model, test_loader, output_dir, config):
    results = {}

    device = config['device']
    criterion = torch.nn.CrossEntropyLoss() 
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
        for batch_idx, batch in enumerate(test_loader, 0):     
            patients, labels = batch
            clinical, cog, demo, gen, img = patients['Clinical'].to(device), patients['Cognitive'].to(device), patients['Demographic'].to(device), patients['Genetics'].to(device).long(), patients['Imaging'].to(device)
            labels = labels.to(device).long()
            clinical = torch.cat((clinical, cog, demo), dim=1)  # Concatenate clinical features

            # severity_score, clin_aux, gen_aux  = model(clinical, img, gen, None)
            severity_score = model(clinical, img, gen, None)

            loss_joint = criterion(severity_score, labels)
            # loss_aux_clin = criterion(clin_aux, labels)
            # loss_aux_gen = criterion(gen_aux, labels)
            v_loss = loss_joint #+ config['alpha'] * loss_aux_clin + config['beta'] * loss_aux_gen
            val_auc += compute_auc(torch.exp(torch.nn.functional.log_softmax(severity_score,dim=1)).detach().cpu().numpy(), labels.detach().cpu().numpy())          
            val_loss += v_loss.item()

            # val_auc_aux_clin += compute_auc(torch.exp(torch.nn.functional.log_softmax(clin_aux,dim=1)).detach().cpu().numpy(), labels.detach().cpu().numpy())
            # val_auc_aux_gen += compute_auc(torch.exp(torch.nn.functional.log_softmax(gen_aux,dim=1)).detach().cpu().numpy(), labels.detach().cpu().numpy())
            # val_loss_aux_clin += loss_aux_clin.item()
            # val_loss_aux_gen += loss_aux_gen.item()  
            val_steps += 1  

    # Return results dictionary
    results['val_loss'] = val_loss / val_steps
    results['val_auc'] = val_auc / val_steps
    results['val_loss_aux_clin'] = val_loss_aux_clin / val_steps
    results['val_loss_aux_gen'] = val_loss_aux_gen / val_steps
    results['val_auc_aux_clin'] = val_auc_aux_clin / val_steps
    results['val_auc_aux_gen'] = val_auc_aux_gen / val_steps

    y_pred = torch.argmax(torch.exp(torch.nn.functional.log_softmax(severity_score, dim=1)), dim=1).detach().cpu().numpy()
    y_test = labels.detach().cpu().numpy()
    metrics = evaluate_model(y_pred, y_test)
    results["balanced_accuracy"] = metrics["balanced_accuracy"]
    results["f1_score"] = metrics["f1_score"]
    results["mean_ppv"] = metrics["mean_ppv"]
    results["mean_npv"] = metrics["mean_npv"]
    results["classification_report"] = metrics["classification_report"]


    print(f"Validation Loss: {results['val_loss']:.4f}, Validation AUC: {results['val_auc']:.4f}, Balanced Accuracy: {results['balanced_accuracy']:.4f}, F1 Score: {results['f1_score']:.4f}")

    return results