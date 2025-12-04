#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <set>
#include <chrono>
#include <cstring>

// IUPAC кодирование
std::unordered_map<char, std::set<char>> IUPAC = {
    {'A', {'A'}}, {'C', {'C'}}, {'G', {'G'}}, {'T', {'T'}},
    {'R', {'A','G'}}, {'Y', {'C','T'}}, {'S', {'G','C'}}, {'W', {'A','T'}},
    {'K', {'G','T'}}, {'M', {'A','C'}}, {'B', {'C','G','T'}}, {'D', {'A','G','T'}},
    {'H', {'A','C','T'}}, {'V', {'A','C','G'}}, {'N', {'A','C','G','T'}}
};

// Чтение мотивов
std::vector<std::string> readMotifs(const std::string &filename) {
    std::ifstream file(filename);
    std::vector<std::string> motifs;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        motifs.push_back(line.substr(0,8));
    }
    return motifs;
}

// Проверка совпадения мотивa и последовательности
bool motifMatches(const std::string &seq, const std::string &motif) {
    for (size_t i = 0; i < motif.size(); ++i) {
        if (IUPAC[motif[i]].find(seq[i]) == IUPAC[motif[i]].end())
            return false;
    }
    return true;
}

// Подсчет совпадений локально
int countMatchesLocal(const std::vector<std::string> &sequences, const std::string &motif) {
    int count = 0;
    #pragma omp parallel for reduction(+:count)
    for (size_t i = 0; i < sequences.size(); ++i) {
        const auto &seq = sequences[i];
        bool matched = false;
        for (size_t j = 0; j <= seq.size() - motif.size(); ++j) {
            if (motifMatches(seq.substr(j, motif.size()), motif)) {
                matched = true;
                break;
            }
        }
        if (matched) count++;
    }
    return count;
}

// Чтение блока ChIP-seq с определенного смещения
std::vector<std::string> readChIPSeqBlock(const std::string &filename, std::streampos start, std::streampos end) {
    std::ifstream file(filename);
    file.seekg(start);
    std::vector<std::string> sequences;
    std::string line, seq;
    while (file.tellg() < end && std::getline(file, line)) {
        if (line.empty() || line[0] == '>') continue;
        seq += line;
        while (seq.size() >= 40) {
            sequences.push_back(seq.substr(0, 40));
            seq = seq.substr(40);
        }
    }
    return sequences;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int maxThreads = omp_get_max_threads();
    if(rank==0)
        std::cout << "Using up to " << maxThreads << " threads per MPI process\n";

    if (argc < 3) {
        if(rank==0) std::cerr << "Usage: " << argv[0] << " <ChIPSeqFile> <MotifFile>\n";
        MPI_Finalize();
        return 1;
    }

    auto programStart = std::chrono::high_resolution_clock::now();

    // ---------- Измерение времени кодировки (чтение + распространение мотивов)
    auto encodingStart = std::chrono::high_resolution_clock::now();

    std::vector<std::string> motifs;
    if(rank==0) motifs = readMotifs(argv[2]);

    int motifCount = motifs.size();
    MPI_Bcast(&motifCount, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(rank!=0) motifs.resize(motifCount);
    for(int i=0;i<motifCount;i++) {
        char buffer[9];
        if(rank==0) strncpy(buffer, motifs[i].c_str(), 8);
        MPI_Bcast(buffer, 8, MPI_CHAR, 0, MPI_COMM_WORLD);
        if(rank!=0) motifs[i] = std::string(buffer,8);
    }

    auto encodingEnd = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> encodingTime = encodingEnd - encodingStart;

    // ---------- Измерение времени чтения блока и поиска мотивов
    auto searchStart = std::chrono::high_resolution_clock::now();

    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    std::streampos fileSize = file.tellg();
    std::streampos blockSize = fileSize / size;
    std::streampos start = rank * blockSize;
    std::streampos end = (rank == size-1) ? fileSize : std::streampos((rank+1) * blockSize);

    auto sequences = readChIPSeqBlock(argv[1], start, end);

    for(auto &motif : motifs) {
        int localCount = countMatchesLocal(sequences, motif);
        int globalCount = 0;
        MPI_Reduce(&localCount, &globalCount, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if(rank==0) {
            double frequency = (double)globalCount / (double)(size*sequences.size());
            std::cout << motif << " : " << globalCount << " matches, frequency = " << frequency << "\n";
        }
    }

    auto searchEnd = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> searchTime = searchEnd - searchStart;

    // ---------- Общее время выполнения
    auto programEnd = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> totalTime = programEnd - programStart;

    if(rank==0) {
        std::cout << "\n===== Timing Results =====\n";
        std::cout << "Encoding (motif loading + broadcast): " << encodingTime.count() << " seconds\n";
        std::cout << "Search (sequence loading + motif matching): " << searchTime.count() << " seconds\n";
        std::cout << "Total execution time: " << totalTime.count() << " seconds\n";
        std::cout << "===========================\n";
    }

    MPI_Finalize();
    return 0;
}