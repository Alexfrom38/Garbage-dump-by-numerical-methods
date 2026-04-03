#include <iostream>
#include <cmath>
#include <memory.h>
#include <chrono>
#include <random>
#include <string.h>
#include <immintrin.h>
#include<omp.h>

void Cholesky_Decomposition(const double *__restrict A, double *__restrict L, const size_t N) {
    static constexpr int nlanes = 4;
    omp_set_num_threads(8); // magic numbers - Mmm.... like a ararat five stars
    #pragma omp parallel for shared (A, L)
    for (long int i = 0; i < N; i++) { // I'm too lazy to do proper type casting.('i' with 'N')
        double* L_row_i = L + i * N;
        const double* A_row_i = A + i * N;

        double sum = 0.0;
        for(size_t k = 0; k < i; k++) {
            sum += L_row_i[k] * L_row_i[k];
        }

        L_row_i[i] = std::sqrt(A_row_i[i] - sum);

        for (size_t j = i + 1; j < N; j++) {
            double* L_j_row = L + j * N;
            const double* A_j_row = A + j * N;

            double sum2 = 0.0; // nice name
            long int k = 0; // amazing name

            __m256d vsum = _mm256_setzero_pd();
            __m256d vsum_strd = _mm256_setzero_pd();

            for (; k <= i - nlanes * 4; k += nlanes * 4) {
                const __m256d vLrowI = _mm256_loadu_pd(&L_row_i[k + 0]);
                const __m256d vLrowJ = _mm256_loadu_pd(&L_j_row[k + 0]);

                vsum = _mm256_fmadd_pd(vLrowI, vLrowJ, vsuma);

                const __m256d vLrowI_strd_1 = _mm256_loadu_pd(&L_row_i[k + 4]);
                const __m256d vLrowJ_strd_1 = _mm256_loadu_pd(&L_j_row[k + 4]);
                vsum_strd = _mm256_fmadd_pd(vLrowI_strd_1, vLrowJ_strd_1, vsum_strd);

                const __m256d vLrowI_strd_2 = _mm256_loadu_pd(&L_row_i[k + 8]);
                const __m256d vLrowJ_strd_2 = _mm256_loadu_pd(&L_j_row[k + 8]);

                vsum = _mm256_fmadd_pd(vLrowI_strd_2, vLrowJ_strd_2, vsum);

                const __m256d vLrowI_strd_3 = _mm256_loadu_pd(&L_row_i[k + 12]);
                const __m256d vLrowJ_strd_3 = _mm256_loadu_pd(&L_j_row[k + 12]);
                vsum_strd = _mm256_fmadd_pd(vLrowI_strd_3, vLrowJ_strd_3, vsum_strd);
            }

            for (; k <= i - nlanes * 2; k += nlanes * 2) {
                const __m256d vLrowI = _mm256_loadu_pd(&L_row_i[k + 0]);
                const __m256d vLrowJ = _mm256_loadu_pd(&L_j_row[k + 0]);

                vsum = _mm256_fmadd_pd(vLrowI, vLrowJ, vsum);

                const __m256d vLrowI_strd = _mm256_loadu_pd(&L_row_i[k + 4]);
                const __m256d vLrowJ_strd = _mm256_loadu_pd(&L_j_row[k + 4]);
                vsum_strd = _mm256_fmadd_pd(vLrowI_strd, vLrowJ_strd, vsum_strd);
            }

            for (; k <= i - nlanes; k += nlanes) {
                const __m256d vLrowI = _mm256_loadu_pd(&L_row_i[k + 0]);
                const __m256d vLrowJ = _mm256_loadu_pd(&L_j_row[k + 0]);

                vsum = _mm256_fmadd_pd(vLrowI, vLrowJ, vsum);
            }
            
            __m128d low  = _mm256_castpd256_pd128(vsum);
            __m128d high = _mm256_extractf128_pd(vsum, 1);
            __m128d sum128 = _mm_add_pd(low, high);
            __m128d sum64 = _mm_hadd_pd(sum128, sum128);
            sum2 = _mm_cvtsd_f64(sum64);

            __m128d low_strd  = _mm256_castpd256_pd128(vsum_strd);
            __m128d high_strd = _mm256_extractf128_pd(vsum_strd, 1);
            __m128d sum128_strd = _mm_add_pd(low_strd, high_strd);
            __m128d sum64_strd = _mm_hadd_pd(sum128_strd, sum128_strd);
            sum2 += _mm_cvtsd_f64(sum64_strd);

            for (; k < i; k++) {
                sum2 += L_j_row[k] * L_row_i[k];
            }

            L_j_row[i] = (A_j_row[i] - sum2) / L_row_i[i];
        }
    }
}

bool cholesky_ref(const double* A, double* L, int n) {

    for (int i = 0; i < n * n; ++i) {
        L[i] = 0.0;
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {

            double sum = 0.0;

            for (int k = 0; k < j; ++k) {
                sum += L[i * n + k] * L[j * n + k];
            }

            if (i == j) {
                double val = A[i * n + i] - sum;

                if (val <= 0.0) {
                    return false;
                }

                L[i * n + j] = std::sqrt(val);
            } else {
                L[i * n + j] = (A[i * n + j] - sum) / L[j * n + j];
            }
        }
    }

    return true;
}

bool compare_matrices_debug(
    const double* A,
    const double* B,
    size_t N,
    double eps = 1e-9
) {
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            size_t idx = i * N + j;

            double diff = std::abs(A[idx] - B[idx]);

            if (diff > eps || std::isnan(A[idx]) || std::isnan(B[idx])) {
                std::cout << "Mismatch at (" << i << ", " << j << "): "
                          << "A=" << A[idx]
                          << ", B=" << B[idx]
                          << ", diff=" << diff << "\n";
                return false;
            }
        }
    }
    return true;
}

void printMatrix(std::vector<double>& matrix, const size_t n) {
    std::cout << std::endl;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            std::cout << matrix[i * n + j] << ' ';
        }
        std::cout << std::endl;
    }
}

int main() {
    static constexpr size_t N = 1111;

    std::vector<double> A(N*N, 0.0);
    std::vector<double> L_ref(N*N, 0.0);
    std::vector<double> L_opt(N*N, 0.0);

    std::random_device rd;
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(0, 30);

    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            double temp = dist(gen);
            A[i * N + j] = temp;
            A[j * N + i] = temp;
        }
    }

    // printMatrix(A, N);
    
    for (size_t i = 0; i < N; i++) {
        double sum = 0.0;
        A[i * N + i] = 0.0;
        for (size_t j = 0; j < N; j++) {
            sum += A[i * N + j];
        }
        A[i * N + i] = sum;
    }
    
    // printMatrix(A, N);
    auto start = std::chrono::high_resolution_clock::now();
    for (int q = 0; q < 20; q++) {
        cholesky_ref(A.data(), L_ref.data(), N);
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "elapsed time(reference): " <<static_cast<double>(ms.count()) / static_cast<double>(20) <<" milliseconds"<< std::endl;


    start = std::chrono::high_resolution_clock::now();
    for (int q = 0; q < 40; q++) {
        Cholesky_Decomposition(A.data(), L_opt.data(), N);
    }
    end = std::chrono::high_resolution_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "elapsed time(opt): " << static_cast<double>(ms.count()) / static_cast<double>(40) <<" milliseconds"<< std::endl;

    std::cout << "are matrixes equals? " << compare_matrices_debug(L_ref.data(), L_opt.data(), N, 1e-9) << std::endl;
}
