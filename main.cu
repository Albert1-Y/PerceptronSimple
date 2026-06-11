//DataSet
// Comando para descargar en google colab
/*

!mkdir -p data
!wget https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz -O data/train-images.gz
!wget https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz -O data/train-labels.gz
!gunzip data/*.gz

*/

//comando para correr en colab
/*

!nvcc -O3 -std=c++17 main.cu -o perceptron_mnist
!./perceptron_mnist

*/

#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <chrono>

// CARGA DE DATOS MNIST
uint32_t swap_endian(uint32_t val) {
    return ((val << 24) & 0xff000000) | ((val <<  8) & 0x00ff0000) | ((val >>  8) & 0x0000ff00) | ((val >> 24) & 0x000000ff);
}

void load_mnist(const std::string& image_file, const std::string& label_file, std::vector<float>& images, std::vector<int>& labels) {
    std::ifstream file(image_file, std::ios::binary);
    std::ifstream file_labels(label_file, std::ios::binary);
    if (!file.is_open() || !file_labels.is_open()) return;

    uint32_t magic, num_items, rows, cols, label_magic, label_items;
    file.read((char*)&magic, 4); file.read((char*)&num_items, 4); num_items = swap_endian(num_items);
    file.read((char*)&rows, 4);  rows = swap_endian(rows); file.read((char*)&cols, 4);  cols = swap_endian(cols);
    file_labels.read((char*)&label_magic, 4); file_labels.read((char*)&label_items, 4); label_items = swap_endian(label_items);

    int image_size = rows * cols;
    images.resize(num_items * image_size);
    labels.resize(label_items);

    std::vector<unsigned char> temp_images(num_items * image_size);
    file.read((char*)temp_images.data(), temp_images.size());
    for (size_t i = 0; i < temp_images.size(); i++) images[i] = temp_images[i] / 255.0f;

    std::vector<unsigned char> temp_labels(label_items);
    file_labels.read((char*)temp_labels.data(), temp_labels.size());
    for (size_t i = 0; i < temp_labels.size(); i++) labels[i] = static_cast<int>(temp_labels[i]);
}



// Perceptron cuda
inline __device__ int activation(float u) {
    return (u > 0.0f) ? 1 : 0;
}

const int INPUT_SIZE = 784;
const int NUM_CLASSES = 10;

__global__ void train_kernel(float* d_X, int* d_labels, float* d_W, float* d_b, float learning_rate, int num_samples) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_samples) return;

    int true_label = d_labels[i];

    for (int c = 0; c < NUM_CLASSES; c++) {
        float sum = d_b[c];
        for (int j = 0; j < INPUT_SIZE; j++) {
            sum += d_X[i * INPUT_SIZE + j] * d_W[j * NUM_CLASSES + c];
        }

        int y_out = activation(sum);
        int target = (c == true_label) ? 1 : 0;

        // w
        int error = target - y_out;
        if (error != 0) {
            atomicAdd(&d_b[c], learning_rate * (float)error);
            for (int j = 0; j < INPUT_SIZE; j++) {
                atomicAdd(&d_W[j * NUM_CLASSES + c], learning_rate * (float)error * d_X[i * INPUT_SIZE + j]);
            }
        }
    }
}

__global__ void evaluate_kernel(float* d_X, int* d_labels, float* d_W, float* d_b, int* d_correct, int num_samples) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_samples) return;

    int best_class = -1;
    float max_sum = -1e9;

    for (int c = 0; c < NUM_CLASSES; c++) {
        float sum = d_b[c];
        for (int j = 0; j < INPUT_SIZE; j++) {
            sum += d_X[i * INPUT_SIZE + j] * d_W[j * NUM_CLASSES + c];
        }

        if (sum > max_sum) {
            max_sum = sum;
            best_class = c;
        }
    }

    if (best_class == d_labels[i]) {
        atomicAdd(d_correct, 1);
    }
}

int main() {
    std::vector<float> train_images;
    std::vector<int> train_labels;

    load_mnist("data/train-images", "data/train-labels", train_images, train_labels);
    int num_samples = train_labels.size();

    float *d_X, *d_W, *d_b, *d_loss;
    int *d_labels, *d_correct;

    cudaMalloc(&d_X, train_images.size() * sizeof(float));
    cudaMalloc(&d_labels, num_samples * sizeof(int));
    cudaMalloc(&d_W, INPUT_SIZE * NUM_CLASSES * sizeof(float));
    cudaMalloc(&d_b, NUM_CLASSES * sizeof(float));
    cudaMalloc(&d_correct, sizeof(int));
    cudaMalloc(&d_loss, sizeof(float));

    cudaMemset(d_W, 0, INPUT_SIZE * NUM_CLASSES * sizeof(float));
    cudaMemset(d_b, 0, NUM_CLASSES * sizeof(float));
    cudaMemcpy(d_X, train_images.data(), train_images.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_labels, train_labels.data(), num_samples * sizeof(int), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (num_samples + threads - 1) / threads;
    float learning_rate = 0.001f;

    std::cout << "\nIniciando entrenamiento en GPU..." << std::endl;
    std::cout << "------------------------------------------------------------------" << std::endl;

    for (int epoch = 1; epoch <= 10; epoch++) {
        auto start_time = std::chrono::high_resolution_clock::now();

        train_kernel<<<blocks, threads>>>(d_X, d_labels, d_W, d_b, learning_rate, num_samples);
        cudaDeviceSynchronize();

        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float, std::milli> duration = end_time - start_time;

        int correct = 0;
        float total_loss = 0.0f;
        cudaMemset(d_correct, 0, sizeof(int));

        evaluate_kernel<<<blocks, threads>>>(d_X, d_labels, d_W, d_b, d_correct, num_samples);
        cudaDeviceSynchronize();

        cudaMemcpy(&correct, d_correct, sizeof(int), cudaMemcpyDeviceToHost);

        float accuracy = (float)correct / num_samples * 100.0f;
        float avg_loss = total_loss / num_samples;

        std::cout << "Epoca " << std::setw(2) << epoch
              << " | Precision: " << std::setprecision(2) << accuracy << "%"
              << " | Tiempo: " << std::setprecision(2) << duration.count() << " ms" << std::endl;
    }
    std::cout << "------------------------------------------------------------------\n" << std::endl;

    // Visualizacion

    int test_idx = 0; // 0 a 59999

    std::vector<float> h_W(INPUT_SIZE * NUM_CLASSES);
    std::vector<float> h_b(NUM_CLASSES);
    cudaMemcpy(h_W.data(), d_W, h_W.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_b.data(), d_b, h_b.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << "--- ANALIZANDO IMAGEN #" << test_idx << " ---" << std::endl;
    std::cout << "Etiqueta real: " << train_labels[test_idx] << "\n\n";

    for(int r = 0; r < 28; r++) {
        for(int c = 0; c < 28; c++) {
            float pixel = train_images[test_idx * INPUT_SIZE + r * 28 + c];
            if(pixel > 0.6f) std::cout << "##";
            else if(pixel > 0.2f) std::cout << "..";
            else std::cout << "  ";
        }
        std::cout << "\n";
    }

    float Z[NUM_CLASSES];
    float max_Z = -1e9;

    for(int c = 0; c < NUM_CLASSES; c++) {
        float sum = h_b[c];
        for(int j = 0; j < INPUT_SIZE; j++) {
            sum += train_images[test_idx * INPUT_SIZE + j] * h_W[j * NUM_CLASSES + c];
        }
        Z[c] = sum;
        if(sum > max_Z) max_Z = sum;
    }

    float sum_exp = 0.0f;
    float A[NUM_CLASSES];
    for(int c = 0; c < NUM_CLASSES; c++) {
        A[c] = expf(Z[c] - max_Z);
        sum_exp += A[c];
    }

    std::cout << "\n--- RESULTADO BINARIO DE LAS 10 NEURONAS ---" << std::endl;
    for(int c = 0; c < NUM_CLASSES; c++) {
        float sum = h_b[c];
        for(int j = 0; j < INPUT_SIZE; j++) sum += train_images[test_idx * INPUT_SIZE + j] * h_W[j * NUM_CLASSES + c];

        int y_out = (sum > 0) ? 1 : 0;
        std::cout << "Neurona " << c << " dice: " << (y_out ? "ACTIVADA (1)" : "INACTIVA (0)") << std::endl;
    }

    cudaFree(d_X); cudaFree(d_labels); cudaFree(d_W); cudaFree(d_b); cudaFree(d_correct); cudaFree(d_loss);
    return 0;
}
