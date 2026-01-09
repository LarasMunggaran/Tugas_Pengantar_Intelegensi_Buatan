#include <iostream>
#include <cmath>
#include <cstdlib>

using namespace std;

// fungsi aktivasi sigmoid
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// turunan sigmoid
double sigmoidDerivative(double x) {
    return x * (1.0 - x);
}

int main() {
    // dataset XOR
    double X[4][2] = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1}
    };

    // target
    double y[4] = {0, 1, 1, 0};

    // bobot random
    double w1[2][2]; // input -> hidden
    double w2[2];    // hidden -> output

    double b1[2]; // bias hidden
    double b2;    // bias output

    // inisialisasi random
    srand(1);
    for(int i=0;i<2;i++){
        for(int j=0;j<2;j++){
            w1[i][j] = ((double) rand() / RAND_MAX) - 0.5;
        }
        b1[i] = ((double) rand() / RAND_MAX) - 0.5;
    }
    for(int i=0;i<2;i++){
        w2[i] = ((double) rand() / RAND_MAX) - 0.5;
    }
    b2 = ((double) rand() / RAND_MAX) - 0.5;

    double learning_rate = 0.5;
    int epochs = 10000;

    // training
    for(int epoch = 0; epoch < epochs; epoch++) {

        for(int n = 0; n < 4; n++) {

            // ------- forward pass -------
            double x1 = X[n][0];
            double x2 = X[n][1];

            double hidden[2];

            for(int i=0;i<2;i++){
                hidden[i] = sigmoid(x1 * w1[0][i] + x2 * w1[1][i] + b1[i]);
            }

            double output = sigmoid(hidden[0] * w2[0] + hidden[1] * w2[1] + b2);

            // ------- error -------
            double error = y[n] - output;

            // ------- backward pass -------
            double d_output = error * sigmoidDerivative(output);

            double d_hidden[2];
            for(int i=0;i<2;i++){
                d_hidden[i] = d_output * w2[i] * sigmoidDerivative(hidden[i]);
            }

            // ------- update bobot -------
            for(int i=0;i<2;i++){
                w2[i] += learning_rate * d_output * hidden[i];
            }
            b2 += learning_rate * d_output;

            w1[0][0] += learning_rate * d_hidden[0] * x1;
            w1[1][0] += learning_rate * d_hidden[0] * x2;

            w1[0][1] += learning_rate * d_hidden[1] * x1;
            w1[1][1] += learning_rate * d_hidden[1] * x2;

            b1[0] += learning_rate * d_hidden[0];
            b1[1] += learning_rate * d_hidden[1];
        }
    }

    // ------- hasil akhir -------
    cout << "Output setelah training:" << endl;
    for(int n = 0; n < 4; n++) {

        double x1 = X[n][0];
        double x2 = X[n][1];

        double hidden[2];
        for(int i=0;i<2;i++){
            hidden[i] = sigmoid(x1 * w1[0][i] + x2 * w1[1][i] + b1[i]);
        }

        double output = sigmoid(hidden[0] * w2[0] + hidden[1] * w2[1] + b2);

        cout << x1 << " XOR " << x2 << " = " << output << endl;
    }

    return 0;
}
