// File: generate_data.cpp
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <ctime>
#include <set>
#include <algorithm>

#define BN_LIB
#include "startup_code.cpp"

using namespace std;

class DataGenerator {
private:
    network& net;
    mt19937 rng;
    uniform_real_distribution<double> uniform_dist;
    map<string, int> name_to_idx;
    
    // ADDED: Variable-specific missing probabilities
    map<string, double> variable_missing_probs;
    
public:
    DataGenerator(network& n, unsigned int seed = 0) 
        : net(n), rng(seed == 0 ? time(nullptr) : seed), uniform_dist(0.0, 1.0) {
        
        // Create name to index mapping
        for (int i = 0; i < net.netSize(); i++) {
            auto node = net.get_nth_node(i);
            name_to_idx[node->get_name()] = i;
        }
        
        // ADDED: Define realistic missing data patterns
        // Higher altitude measurements are harder to obtain
        variable_missing_probs["HighLevelClouds"] = 0.25;
        variable_missing_probs["MidLevelClouds"] = 0.20;
        variable_missing_probs["LowLevelClouds"] = 0.15;
        variable_missing_probs["WindAloft"] = 0.20;
        variable_missing_probs["HAIL"] = 0.05;
        variable_missing_probs["Temperature"] = 0.03;
        variable_missing_probs["Pressure"] = 0.05;
    }
    
    // Sample from categorical distribution
    int sample_categorical(const vector<float>& probs) {
        double r = uniform_dist(rng);
        double cumsum = 0.0;
        
        for (size_t i = 0; i < probs.size(); i++) {
            cumsum += probs[i];
            if (r <= cumsum) {
                return i;
            }
        }
        return probs.size() - 1;
    }
    
    // Get CPT index for given parent values
    int get_cpt_index(Graph_Node* node, const vector<int>& parent_values) {
        vector<string> parents = node->get_Parents();
        int n_values = node->get_nvalues();
        
        if (parents.empty()) {
            return 0;
        }
        
        int config_idx = 0;
        int multiplier = 1;
        
        for (int p = parents.size() - 1; p >= 0; p--) {
            config_idx += parent_values[p] * multiplier;
            auto parent_node = net.search_node(parents[p]);
            multiplier *= parent_node->get_nvalues();
        }
        
        return config_idx * n_values;
    }
    
    // Generate complete record using forward sampling
    vector<string> generate_complete_record() {
        vector<string> record(net.netSize());
        vector<int> value_indices(net.netSize());
        
        // Process nodes in topological order
        for (int i = 0; i < net.netSize(); i++) {
            auto node = net.get_nth_node(i);
            vector<string> values = node->get_values();
            vector<string> parents = node->get_Parents();
            vector<float> cpt = node->get_CPT();
            
            // Get parent values
            vector<int> parent_values;
            for (const string& parent_name : parents) {
                int parent_idx = name_to_idx[parent_name];
                parent_values.push_back(value_indices[parent_idx]);
            }
            
            // Get probability distribution for this node
            int cpt_base = get_cpt_index(&(*node), parent_values);
            vector<float> probs(values.size());
            for (size_t v = 0; v < values.size(); v++) {
                probs[v] = cpt[cpt_base + v];
            }
            
            // Sample value
            int sampled_idx = sample_categorical(probs);
            value_indices[i] = sampled_idx;
            record[i] = values[sampled_idx];
        }
        
        return record;
    }
    
    // FIXED: Generate record with realistic missing patterns
    vector<string> generate_record(double base_missing_prob = 0.1) {
        vector<string> record = generate_complete_record();
        
        // Decide if this record should have a missing value
        if (uniform_dist(rng) >= base_missing_prob) {
            return record;  // Complete record
        }
        
        // This record will have a missing value - choose which variable
        // Use variable-specific weights to determine which one
        vector<double> weights(net.netSize());
        double total_weight = 0.0;
        
        for (int i = 0; i < net.netSize(); i++) {
            auto node = net.get_nth_node(i);
            string var_name = node->get_name();
            
            // Use variable-specific weight, or 1.0 if not specified
            double weight = 1.0;
            if (variable_missing_probs.count(var_name)) {
                weight = variable_missing_probs[var_name] * 10.0;  // Scale up for better distribution
            }
            
            weights[i] = weight;
            total_weight += weight;
        }
        
        // Choose which variable to make missing (weighted random)
        double r = uniform_dist(rng) * total_weight;
        double cumsum = 0.0;
        
        for (int i = 0; i < net.netSize(); i++) {
            cumsum += weights[i];
            if (r <= cumsum) {
                record[i] = "?";
                break;
            }
        }
        
        return record;
    }
    
    // Generate dataset
    void generate_dataset(const string& filename, int n_records, 
                         double missing_prob = 0.1, bool quoted = true) {
        ofstream file(filename);
        if (!file.is_open()) {
            cerr << "Error: Cannot open " << filename << " for writing" << endl;
            return;
        }
        
        cout << "Generating " << n_records << " records..." << endl;
        cout << "Base missing probability: " << (missing_prob * 100) << "%" << endl;
        
        int complete_count = 0;
        int missing_count = 0;
        vector<int> missing_per_variable(net.netSize(), 0);
        
        for (int i = 0; i < n_records; i++) {
            vector<string> record = generate_record(missing_prob);
            
            // Count statistics
            bool has_missing = false;
            for (size_t j = 0; j < record.size(); j++) {
                if (record[j] == "?") {
                    has_missing = true;
                    missing_per_variable[j]++;
                    break;
                }
            }
            
            if (has_missing) missing_count++;
            else complete_count++;
            
            // Write record
            for (size_t j = 0; j < record.size(); j++) {
                if (j > 0) file << " ";
                
                if (quoted && record[j] != "?") {
                    file << "\"" << record[j] << "\"";
                } else {
                    file << record[j];
                }
            }
            file << endl;
            
            if ((i + 1) % 1000 == 0) {
                cout << "Generated " << (i + 1) << " records..." << endl;
            }
        }
        
        file.close();
        
        cout << "\nDataset generated successfully!" << endl;
        cout << "Complete records: " << complete_count << endl;
        cout << "Records with missing values: " << missing_count << endl;
        
        // ADDED: Show missing data distribution
        cout << "\nTop variables with missing data:" << endl;
        vector<pair<int, int>> var_counts;
        for (int i = 0; i < net.netSize(); i++) {
            if (missing_per_variable[i] > 0) {
                var_counts.push_back({missing_per_variable[i], i});
            }
        }
        sort(var_counts.rbegin(), var_counts.rend());
        
        for (int i = 0; i < min(10, (int)var_counts.size()); i++) {
            int count = var_counts[i].first;
            int idx = var_counts[i].second;
            auto node = net.get_nth_node(idx);
            cout << "  " << node->get_name() << ": " << count 
                 << " (" << (100.0 * count / n_records) << "%)" << endl;
        }
        
        cout << "\nOutput written to: " << filename << endl;
    }
    
    // FIXED: Generate extreme weather using rejection sampling
    void generate_extreme_weather_dataset(const string& filename, int n_records) {
        ofstream file(filename);
        if (!file.is_open()) {
            cerr << "Error: Cannot open " << filename << " for writing" << endl;
            return;
        }
        
        cout << "Generating extreme weather dataset..." << endl;
        
        // Find indices of key weather variables
        int hail_idx = -1, severe_storm_idx = -1, tornado_idx = -1;
        for (int i = 0; i < net.netSize(); i++) {
            string name = net.get_nth_node(i)->get_name();
            if (name == "HAIL") hail_idx = i;
            else if (name == "SevereStorm") severe_storm_idx = i;
            else if (name == "Tornado") tornado_idx = i;
        }
        
        int generated = 0;
        int attempts = 0;
        int rejected = 0;
        const int MAX_ATTEMPTS = n_records * 20;
        
        while (generated < n_records && attempts < MAX_ATTEMPTS) {
            attempts++;
            vector<string> record = generate_complete_record();
            
            // FIXED: Use rejection sampling instead of overriding
            bool is_extreme = false;
            if (hail_idx >= 0 && record[hail_idx] == "True") is_extreme = true;
            if (severe_storm_idx >= 0 && record[severe_storm_idx] == "True") is_extreme = true;
            if (tornado_idx >= 0 && record[tornado_idx] == "True") is_extreme = true;
            
            // Accept 100% of extreme weather, 10% of normal weather
            bool accept = is_extreme || (uniform_dist(rng) < 0.1);
            
            if (accept) {
                // Add missing values with realistic pattern
                if (uniform_dist(rng) < 0.15) {  // 15% of records have missing data
                    // Choose a random variable (weighted by difficulty)
                    double r = uniform_dist(rng);
                    
                    for (int i = 0; i < net.netSize(); i++) {
                        auto node = net.get_nth_node(i);
                        string var_name = node->get_name();
                        
                        double threshold = 1.0 / net.netSize();  // Default: uniform
                        if (variable_missing_probs.count(var_name)) {
                            threshold = variable_missing_probs[var_name] / 2.0;  // More likely to be missing
                        }
                        
                        if (r < threshold) {
                            record[i] = "?";
                            break;
                        }
                        
                        r -= threshold;  // Accumulate thresholds
                    }
                }
                
                // Write record
                for (size_t j = 0; j < record.size(); j++) {
                    if (j > 0) file << " ";
                    if (record[j] != "?") {
                        file << "\"" << record[j] << "\"";
                    } else {
                        file << record[j];
                    }
                }
                file << endl;
                generated++;
                
                if (generated % 1000 == 0) {
                    cout << "Generated " << generated << " records (acceptance rate: " 
                         << (100.0 * generated / attempts) << "%)" << endl;
                }
            } else {
                rejected++;
            }
        }
        
        file.close();
        
        if (generated < n_records) {
            cout << "WARNING: Only generated " << generated << " records out of " 
                 << n_records << " requested" << endl;
        }
        
        cout << "Extreme weather dataset generated: " << filename << endl;
        cout << "Total attempts: " << attempts << endl;
        cout << "Accepted: " << generated << " (" << (100.0 * generated / attempts) << "%)" << endl;
        cout << "Rejected: " << rejected << " (" << (100.0 * rejected / attempts) << "%)" << endl;
    }
};

int main(int argc, char* argv[]) {
    // Default values
    string network_file = "gold_hailfinder.bif";
    string output_file = "synthetic_data.dat";
    int n_records = 10000;
    double missing_prob = 0.1;
    unsigned int seed = 0;
    bool extreme_weather = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        
        if (arg == "-n" && i + 1 < argc) {
            n_records = atoi(argv[++i]);
        } else if (arg == "-m" && i + 1 < argc) {
            missing_prob = atof(argv[++i]);
        } else if (arg == "-s" && i + 1 < argc) {
            seed = atoi(argv[++i]);
        } else if (arg == "-o" && i + 1 < argc) {
            output_file = argv[++i];
        } else if (arg == "-b" && i + 1 < argc) {
            network_file = argv[++i];
        } else if (arg == "-e") {
            extreme_weather = true;
        } else if (arg == "-h" || arg == "--help") {
            cout << "Usage: " << argv[0] << " [options]" << endl;
            cout << "Options:" << endl;
            cout << "  -n <count>     Number of records to generate (default: 10000)" << endl;
            cout << "  -m <prob>      Base probability of missing values (default: 0.1)" << endl;
            cout << "  -s <seed>      Random seed (default: time-based)" << endl;
            cout << "  -o <file>      Output filename (default: synthetic_data.dat)" << endl;
            cout << "  -b <file>      BIF network file (default: gold_hailfinder.bif)" << endl;
            cout << "  -e             Generate extreme weather dataset (rejection sampling)" << endl;
            cout << "  -h, --help     Show this help message" << endl;
            return 0;
        }
    }
    
    cout << "=== Weather Data Generator ===" << endl;
    cout << "Network file: " << network_file << endl;
    cout << "Output file: " << output_file << endl;
    cout << "Number of records: " << n_records << endl;
    cout << "Base missing probability: " << (missing_prob * 100) << "%" << endl;
    cout << "Random seed: " << (seed == 0 ? "time-based" : to_string(seed)) << endl;
    cout << endl;
    
    // Load network
    network net = read_network(network_file.c_str());
    cout << "Network loaded: " << net.netSize() << " nodes" << endl;
    
    // Create generator
    DataGenerator generator(net, seed);
    
    // Generate dataset
    if (extreme_weather) {
        generator.generate_extreme_weather_dataset(output_file, n_records);
    } else {
        generator.generate_dataset(output_file, n_records, missing_prob);
    }
    
    return 0;
}