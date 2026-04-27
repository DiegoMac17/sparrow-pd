import torch, subprocess
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, classification_report, balanced_accuracy_score, f1_score, confusion_matrix
import numpy as np

def compute_auc(output,target):
    # FIXME: currently if batch has only one class return AUC of 0.5
    if len(np.unique(np.round(output[:,0]))) == 1 and output.shape[1] == 2 and len(np.unique(np.round(target))) != 1:
        return 0.5
    
    if len(np.unique(np.round(output[:,0]))) == 1 and len(np.unique(np.round(target))) == 1:
        return 1.0
    
    if len(np.unique(np.round(output[:,0]))) == 2 and len(np.unique(np.round(target))) == 1: # FIXME: this is not correct, but patch for now.
        return 1.0

    if len(np.unique(target)) == 2:
        micro_roc_auc_ovo = roc_auc_score(
            target,
            output[:,1]
        )
    else:
        micro_roc_auc_ovo = roc_auc_score(
            target,
            output,
            multi_class="ovo",
            average="macro",
            labels=np.asarray([0,1,2,3])
        )

    return micro_roc_auc_ovo

def compute_auc_pr(output, target):
    """
    Compute the Area Under the Precision-Recall Curve (AUC-PR).

    Parameters:
    output (array): Output scores, where each row corresponds to a sample and each column to a class.
    target (array): True binary labels.

    Returns:
    float: AUC-PR value.
    """
    # Handle edge cases
    if len(np.unique(np.round(output[:, 0]))) == 1 and output.shape[1] == 2 and len(np.unique(np.round(target))) != 1:
        return 0.5

    if len(np.unique(np.round(output[:, 0]))) == 1 and len(np.unique(np.round(target))) == 1:
        return 1.0

    if len(np.unique(np.round(output[:, 0]))) == 2 and len(np.unique(np.round(target))) == 1:
        return 1.0

    # Calculate AUC-PR for binary classification
    if len(np.unique(target)) == 2:
        auc_pr = average_precision_score(target, output[:, 1])
    # Calculate AUC-PR for multi-class classification
    else:
        auc_pr = average_precision_score(
            target,
            output,
            average="macro"
        )

    return auc_pr


def print_gpu_mem():
    print("GPU memory usage:")
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / (1024**2)
        reserved = torch.cuda.memory_reserved(i) / (1024**2)
        print(f"  GPU {i}: allocated={alloc:.2f}MB reserved={reserved:.2f}MB")

def select_gpu(num_gpus=1,verbose=False):
    # Run the nvidia-smi command to get GPU information
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader'], capture_output=True, text=True)
    print(result.stdout)

    # Parse the output to get GPU index and memory usage
    gpu_info = result.stdout.strip().split('\n')
    gpu_info = [info.split(',') for info in gpu_info]
    gpu_info = [(info[0], int(info[1].split()[0])) for info in gpu_info]

    # Sort the GPU info based on memory usage
    sorted_gpu_info = sorted(gpu_info, key=lambda x: x[1])

    if verbose:
        # Print the GPU info with least memory usage
        for gpu in sorted_gpu_info:
            print(f"GPU {gpu[0]}: Memory Usage {gpu[1]} MB")
    
    # Select the first num_gpus GPUs with least memory usage
    selected_gpus = [gpu[0] for gpu in sorted_gpu_info[:num_gpus]]
    return selected_gpus

def evaluate_model(y_pred, y_test):
    """
    Given a fitted model and test split, compute accuracy, ROC-AUC,
    and print a classification report. Returns a dict of metrics.
    """

    metrics = {}
    metrics["accuracy"] = accuracy_score(y_test, y_pred)


    metrics["classification_report"] = classification_report(y_test, y_pred, output_dict=True)

    metrics["balanced_accuracy"] = balanced_accuracy_score(y_test, y_pred)
    metrics["f1_score"] = f1_score(y_test, y_pred, average='macro')
    labels = np.unique(y_test)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    total = cm.sum()

    ppvs = []
    npvs = []
    for i, _ in enumerate(labels):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = total - (TP + FP + FN)

        ppv = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        npv = TN / (TN + FN) if (TN + FN) > 0 else 0.0

        ppvs.append(ppv)
        npvs.append(npv)

    metrics["mean_ppv"] = np.mean(ppvs)
    metrics["mean_npv"] = np.mean(npvs)
    return metrics

# Adapted from https://debuggercafe.com/saving-and-loading-the-best-model-in-pytorch/
class SaveBestModel:
    """
    Class to save the best model while training. If the current epoch's 
    validation loss is less than the previous least less, then save the
    model state.
    """
    def __init__(
        self, best_valid_auc=float(0)
    ):
        self.best_valid_auc = best_valid_auc
        
    def __call__(
        self, current_valid_auc, 
        epoch, model, optimizer, path
    ):
        if self.best_valid_auc < current_valid_auc :
            self.best_valid_auc = current_valid_auc
            # print(f"\nBest validation auc: {self.best_valid_auc}")
            # print(f"\nSaving best model for epoch: {epoch+1}\n")
            torch.save((model.state_dict(), optimizer.state_dict()), path)
            # torch.save({
            #     'model_state_dict': model.state_dict(),
            #     'optimizer_state_dict': optimizer.state_dict(),
            #     }, path)