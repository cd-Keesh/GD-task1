# GDG AI/ML Induction - Task 1

## Objective:

Implementation of binary classification model from scratch using Numpy to distinguish between genuine and counterfeit banknotes.
The model uses forward propogation with initialized weights and bias then moves on to determine loss via binary cross entropy loss function and then uses gradient descent to determine optimal weights and bias to minimize binary cross-entropy loss.

## Dataset:

UCI Banknote Authentication Dataset
- Total samples: 1,372
- Duplicate samples removed: 24
- Unique samples: 1,348
- Training samples: 1,078
- Testing samples: 270

Input features - 4 variables => x1,x2,x3,x4
Source: https://archive.ics.uci.edu/dataset/267/banknote+authentication

## Libraries Used:

-Numpy => Mathematical operations and model implementation
-Matplotlib => Data visualization
-Sckit-learn => Train-test splitting only

## Implementation:
-Load data and remove duplicantes
-Split data by 80/20 for training and testing
-standaradize features using standard deviation
-Initialize weights & bias to zero
-Difine Sigmoid function
-Implement forward propogation
-Calculate Binary Cross-Entropy loss
-Calculate gradients using backpropagation
-Update weights and biasusing gradient descents for 1000 cycles or until 99% accuracy is achieved
-Evaluate the model on unseen test data

## Maths Behind it all:🎉
### Linear Combination => Z = X*W +b OR Z = X@W +b
### Sigmoid Function => y_hat = 1/(1+e^(-Z))
### Binary Cross-Entropy Loss => (-1/n) sum[(y[i]*log(y_hat[i]) + (1-y[i])log(1-y_hat[i])] from i=1 to n
### Gradient Descent => W = W-alpha(delW) && b = b-alpha(delB)  *Alpha = learning rate

## Results:
I set the training loop to stop at 99% training accuracy or 1,000 epochs, whichever came first. At a learning rate of 0.1, the model reached the epoch limit.
| Parameter              |   Value  |
|------------------------|----------|
| Learning Rate          |    0.1   |
| Epochs                 |    1000  |
| Final Training Loss    |  0.06867 |
| Training Accuracy      |   98.79% |
| Testing Accuracy       |   99.63% |
| Correct Predictions    |    269   |
| Incorrect Predictions  |     1    |

### Learning Rate Results:

I reset the weights and bias to zero for each run and disabled early stopping. All three runs used the same training data and exactly 1,000 updates.

| Learning rate | Loss at epoch 100 | Loss at epoch 1,000 | Training accuracy |
|---------------|-------------------|---------------------|-------------------|
| 0.001         |           0.67528 |             0.55801 |            86.73% |
| 0.1           |           0.27038 |             0.06867 |            98.79% |
| 10.0          |           0.02543 |             0.01598 |            99.35% |

The smallest rate made slow progress. At 10.0, the model reached a lower training loss in 100 epochs than the 0.1 model reached in 1,000. I saw no divergence at 10.0 in this experiment.

The 99.63% test accuracy belongs to the original 0.1 model. To choose a rate for performance on new data, I would compare the three runs on a separate validation set.

## Conclusion

The logistic regression model successfully classified 269 out of 270 unseen banknotes, achieving a testing accuracy of 99.63%.

## AI Usage Declaration

ChatGPT was used to understand mathematical concepts, derive formulas and assist in debugging.
Under the code, ChatGPT was used to build graphs using matplotlib and document everything.
I also took help in writing repitative code such as writing shape of every matrices.

## Author:
Keshav Sharma
B.tech CSE'30
NIT CALICUT
