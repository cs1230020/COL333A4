#define BN_LIB
#include "startup_code.cpp"
#include <cmath>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <map>
#include <algorithm>
#include <vector>
#include <string>
#include <iostream>

using namespace std;

const double SMOOTHING = 0.5;  // Laplace smoothing parameter

void add_complete_record_counts(network& net, 
                                const vector<string>& record,
                                vector<map<vector<int>, vector<double>>>& counts,
                                map<string, int>& name_to_idx,
                                double weight);
vector<double> infer_missing_variable(network& net, 
                                       vector<string>& record,
                                       int missing_idx,
                                       map<string, int>& name_to_idx);
// ==================== HELPER FUNCTIONS ====================

// Create mapping from variable name to index
map<string, int> create_name_to_index_map(network& net) {
    map<string, int> name_to_idx;
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        name_to_idx[node->get_name()] = i;
    }
    return name_to_idx;
}

// Read data from file
vector<vector<string>> read_data(const string& filename, network& net) {
    vector<vector<string>> data;
    ifstream file(filename);
    
    if (!file.is_open()) {
        cerr << "Error: Cannot open " << filename << endl;
        return data;
    }
    
    string line;
    int line_num = 0;
    while (getline(file, line)) {
        line_num++;
        
        // Trim whitespace
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == string::npos) continue;  // Empty line
        size_t last = line.find_last_not_of(" \t\r\n");
        line = line.substr(first, (last - first + 1));
        
        if (line.empty()) continue;
        
        vector<string> record;
        size_t pos = 0;
        
        // Parse each field
        while (pos < line.length()) {
            // Skip whitespace and commas
            while (pos < line.length() && (line[pos] == ' ' || line[pos] == ',' || line[pos] == '\t')) {
                pos++;
            }
            
            if (pos >= line.length()) break;
            
            string value;
            
            // Check if value is quoted
            if (line[pos] == '"') {
                pos++;  // Skip opening quote
                while (pos < line.length() && line[pos] != '"') {
                    value += line[pos++];
                }
                if (pos < line.length()) pos++;  // Skip closing quote
            } else {
                // Unquoted value - read until space or comma
                while (pos < line.length() && line[pos] != ' ' && line[pos] != ',' && line[pos] != '\t') {
                    value += line[pos++];
                }
            }
            
            if (!value.empty()) {
                record.push_back(value);
            }
        }
        
        // Validate record size
        if (record.size() == (size_t)net.netSize()) {
            data.push_back(record);
        } else if (!record.empty()) {
            cerr << "Warning line " << line_num << ": Got " << record.size() 
                 << " fields, expected " << net.netSize() << endl;
            if (line_num <= 3) {  // Show first few lines for debugging
                cerr << "  Line content: " << line << endl;
            }
        }
    }
    
    file.close();
    
    if (data.empty()) {
        cerr << "ERROR: No valid records loaded from " << filename << "!" << endl;
        cerr << "Check if file exists and format is correct." << endl;
    }
    
    return data;
}

// ==================== INITIALIZATION ====================

void initialize_CPTs(network& net, const vector<vector<string>>& data, 
                     map<string, int>& name_to_idx) {
    
    
    // PHASE 1: Initialize from complete records only
    vector<map<vector<int>, vector<double>>> counts(net.netSize());
    
    for (const auto& record : data) {
        bool is_complete = true;
        for (const auto& val : record) {
            if (val == "?") {
                is_complete = false;
                break;
            }
        }
        
        if (is_complete) {
            add_complete_record_counts(net, record, counts, name_to_idx, 1.0);
        }
    }
    
    // Convert counts to initial probabilities
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        int n_values = node->get_nvalues();
        vector<string> parents = node->get_Parents();
        
        int num_configs = 1;
        for (const string& parent_name : parents) {
            auto parent_node = net.search_node(parent_name);
            num_configs *= parent_node->get_nvalues();
        }
        
        int cpt_size = n_values * num_configs;
        vector<float> cpt(cpt_size);
        
        for (int config = 0; config < num_configs; config++) {
            int cpt_base = config * n_values;
            
            // Convert config index to parent values
            vector<int> parent_config;
            int temp = config;
            for (int p = parents.size() - 1; p >= 0; p--) {
                auto parent_node = net.search_node(parents[p]);
                int parent_nvalues = parent_node->get_nvalues();
                parent_config.insert(parent_config.begin(), temp % parent_nvalues);
                temp /= parent_nvalues;
            }
            
            // Get counts or use smoothing
            double total = SMOOTHING * n_values;
            vector<double> value_counts(n_values, SMOOTHING);
            
            if (counts[i].find(parent_config) != counts[i].end()) {
                for (int v = 0; v < n_values; v++) {
                    value_counts[v] += counts[i][parent_config][v];
                    total += counts[i][parent_config][v];
                }
            }
            
            // Normalize
            for (int v = 0; v < n_values; v++) {
                cpt[cpt_base + v] = value_counts[v] / total;
            }
        }
        
        node->set_CPT(cpt);
    }
    
    // PHASE 2: Refine with incomplete records (mini EM)
    cout << "Refining initialization with incomplete records..." << flush;
    
    const int INIT_ITERATIONS = 3;  // Just a few iterations
    
    for (int iter = 0; iter < INIT_ITERATIONS; iter++) {
        // E-step on incomplete records only
        vector<map<vector<int>, vector<double>>> incomplete_counts(net.netSize());
        
        int incomplete_count = 0;
        for (const auto& record : data) {
            // Find if incomplete
            int missing_idx = -1;
            for (size_t i = 0; i < record.size(); i++) {
                if (record[i] == "?") {
                    missing_idx = i;
                    break;
                }
            }
            
            if (missing_idx != -1) {
                // Process incomplete record
                incomplete_count++;
                vector<string> record_copy = record;
                vector<double> posteriors = infer_missing_variable(net, record_copy,
                                                                   missing_idx, 
                                                                   name_to_idx);
                
                auto missing_node = net.get_nth_node(missing_idx);
                vector<string> possible_values = missing_node->get_values();
                
                for (size_t v = 0; v < possible_values.size(); v++) {
                    vector<string> complete_record = record;
                    complete_record[missing_idx] = possible_values[v];
                    
                    double weight = posteriors[v];
                    add_complete_record_counts(net, complete_record, 
                                              incomplete_counts, name_to_idx, weight);
                }
            }
        }
        
        // M-step: Update CPTs with both complete and incomplete counts
        for (int i = 0; i < net.netSize(); i++) {
            auto node = net.get_nth_node(i);
            int n_values = node->get_nvalues();
            vector<string> parents = node->get_Parents();
            
            int num_configs = 1;
            for (const string& parent_name : parents) {
                auto parent_node = net.search_node(parent_name);
                num_configs *= parent_node->get_nvalues();
            }
            
            int cpt_size = n_values * num_configs;
            vector<float> new_cpt(cpt_size);
            
            // Start with smoothing
            for (int j = 0; j < cpt_size; j++) {
                new_cpt[j] = SMOOTHING;
            }
            
            // Add counts from complete records (already processed)
            for (const auto& entry : counts[i]) {
                vector<int> parent_config = entry.first;
                vector<double> value_counts = entry.second;
                
                int config_linear_idx = 0;
                int multiplier = 1;
                for (int p = parent_config.size() - 1; p >= 0; p--) {
                    config_linear_idx += parent_config[p] * multiplier;
                    multiplier *= net.search_node(parents[p])->get_nvalues();
                }
                
                int cpt_base = config_linear_idx * n_values;
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base + v] += value_counts[v];
                }
            }
            
            // Add counts from incomplete records
            for (const auto& entry : incomplete_counts[i]) {
                vector<int> parent_config = entry.first;
                vector<double> value_counts = entry.second;
                
                int config_linear_idx = 0;
                int multiplier = 1;
                for (int p = parent_config.size() - 1; p >= 0; p--) {
                    config_linear_idx += parent_config[p] * multiplier;
                    multiplier *= net.search_node(parents[p])->get_nvalues();
                }
                
                int cpt_base = config_linear_idx * n_values;
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base + v] += value_counts[v];
                }
            }
            
            // Normalize
            for (int config = 0; config < num_configs; config++) {
                int cpt_base = config * n_values;
                double total = 0.0;
                
                for (int v = 0; v < n_values; v++) {
                    total += new_cpt[cpt_base + v];
                }
                
                if (total > 0) {
                    for (int v = 0; v < n_values; v++) {
                        new_cpt[cpt_base + v] /= total;
                    }
                } else {
                    for (int v = 0; v < n_values; v++) {
                        new_cpt[cpt_base + v] = 1.0 / n_values;
                    }
                }
            }
            
            node->set_CPT(new_cpt);
        }
        
        if (iter == 0) {
            cout << " (" << incomplete_count << " incomplete records)" << flush;
        }
    }
    
    cout << " Done!" << endl;
}

// ==================== CPT INDEXING ====================

// Get CPT index for a given record and node
int get_cpt_index(Graph_Node* node, const vector<string>& record, 
                  network& net, map<string, int>& name_to_idx) {
    vector<string> parents = node->get_Parents();
    int n_values = node->get_nvalues();
    
    if (parents.empty()) {
        return 0;
    }
    
    // Calculate parent configuration index (row-major)
    int config_idx = 0;
    int multiplier = 1;
    
    for (int p = parents.size() - 1; p >= 0; p--) {
        string parent_name = parents[p];
        int parent_idx = name_to_idx[parent_name];
        auto parent_node = net.search_node(parent_name);  // Changed to search_node
        
        string parent_value = record[parent_idx];
        vector<string> parent_values = parent_node->get_values();
        
        int value_idx = 0;
        for (size_t v = 0; v < parent_values.size(); v++) {
            if (parent_values[v] == parent_value) {
                value_idx = v;
                break;
            }
        }
        
        config_idx += value_idx * multiplier;
        multiplier *= parent_node->get_nvalues();
    }
    
    return config_idx * n_values;
}

// Get probability from CPT
double get_probability(Graph_Node* node, int value_idx, 
                       const vector<string>& record, 
                       network& net, map<string, int>& name_to_idx) {
    vector<float> cpt = node->get_CPT();
    int cpt_base = get_cpt_index(node, record, net, name_to_idx);
    return cpt[cpt_base + value_idx];
}

// ==================== INFERENCE ====================

// Compute joint probability of a complete assignment
double compute_joint_probability(network& net, vector<string>& assignment,
                                  map<string, int>& name_to_idx) {
    double prob = 1.0;
    
    for (int i = 0; i < net.netSize(); i++) {
        auto node_iter = net.get_nth_node(i);
        Graph_Node* node = &(*node_iter);  // Convert iterator to pointer
        vector<string> values = node->get_values();
        
        string value = assignment[i];
        int value_idx = 0;
        for (size_t v = 0; v < values.size(); v++) {
            if (values[v] == value) {
                value_idx = v;
                break;
            }
        }
        
        double local_prob = get_probability(node, value_idx, assignment, 
                                            net, name_to_idx);
        prob *= local_prob;
        
        if (prob < 1e-300) {
            return 1e-300;
        }
    }
    
    return prob;
}

// Compute joint probability in log space (MORE STABLE VERSION)
double compute_joint_log_probability(network& net, vector<string>& assignment,
                                      map<string, int>& name_to_idx) {
    double log_prob = 0.0;
    const double MIN_PROB = 1e-10;  // Higher than 1e-300 for better stability
    
    for (int i = 0; i < net.netSize(); i++) {
        auto node_iter = net.get_nth_node(i);
        Graph_Node* node = &(*node_iter);
        vector<string> values = node->get_values();
        
        string value = assignment[i];
        int value_idx = 0;
        for (size_t v = 0; v < values.size(); v++) {
            if (values[v] == value) {
                value_idx = v;
                break;
            }
        }
        
        double local_prob = get_probability(node, value_idx, assignment, 
                                            net, name_to_idx);
        
        // Clamp to minimum probability
        if (local_prob < MIN_PROB) local_prob = MIN_PROB;
        log_prob += log(local_prob);
    }
    
    return log_prob;
}

// IMPROVED log-sum-exp with better numerical stability
double log_sum_exp(const vector<double>& log_values) {
    if (log_values.empty()) return -INFINITY;
    
    // Find maximum
    double max_val = *max_element(log_values.begin(), log_values.end());
    
    // Handle case where all values are -infinity
    if (isinf(max_val) && max_val < 0) {
        return -INFINITY;
    }
    
    // Compute log(sum(exp(x - max)))
    double sum = 0.0;
    for (double log_val : log_values) {
        if (!isinf(log_val)) {  // Skip -infinity values
            sum += exp(log_val - max_val);
        }
    }
    
    return max_val + log(sum);
}

// IMPROVED inference with better numerical stability
vector<double> infer_missing_variable(network& net, 
                                       vector<string>& record,
                                       int missing_idx,
                                       map<string, int>& name_to_idx) {
    auto missing_node = net.get_nth_node(missing_idx);
    vector<string> possible_values = missing_node->get_values();
    int n_values = possible_values.size();
    
    vector<double> log_probabilities(n_values);
    
    // Compute log P(missing_var = v, observed) for each value
    for (int v = 0; v < n_values; v++) {
        vector<string> complete_record = record;
        complete_record[missing_idx] = possible_values[v];
        
        log_probabilities[v] = compute_joint_log_probability(net, complete_record, 
                                                              name_to_idx);
    }
    
    // Compute log P(observed) = log(sum_v P(missing_var=v, observed))
    double log_normalizer = log_sum_exp(log_probabilities);
    
    // Compute normalized probabilities in log space
    vector<double> probabilities(n_values);
    
    for (int v = 0; v < n_values; v++) {
        // P(missing_var=v | observed) = P(missing_var=v, observed) / P(observed)
        // In log space: log(P) = log(joint) - log(normalizer)
        double log_prob = log_probabilities[v] - log_normalizer;
        probabilities[v] = exp(log_prob);
        
        // Clamp to valid range
        if (probabilities[v] < 1e-10) probabilities[v] = 1e-10;
        if (probabilities[v] > 1.0) probabilities[v] = 1.0;
    }
    
    // Final normalization (safety check)
    double sum = 0.0;
    for (int v = 0; v < n_values; v++) {
        sum += probabilities[v];
    }
    
    if (sum > 0 && fabs(sum - 1.0) > 1e-6) {
        for (int v = 0; v < n_values; v++) {
            probabilities[v] /= sum;
        }
    }
    
    return probabilities;
}

// ==================== E-STEP ====================

void add_complete_record_counts(network& net, 
                                const vector<string>& record,
                                vector<map<vector<int>, vector<double>>>& counts,
                                map<string, int>& name_to_idx,
                                double weight) {
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        vector<string> values = node->get_values();
        vector<string> parents = node->get_Parents();
        
        // Find value index
        string value = record[i];
        int value_idx = 0;
        for (size_t v = 0; v < values.size(); v++) {
            if (values[v] == value) {
                value_idx = v;
                break;
            }
        }
        
        // Get parent configuration
        vector<int> parent_config;
        for (const string& parent_name : parents) {
            int parent_idx = name_to_idx[parent_name];
            auto parent_node = net.search_node(parent_name);  // Changed to search_node
            string parent_value = record[parent_idx];
            vector<string> parent_values = parent_node->get_values();
            
            int parent_value_idx = 0;
            for (size_t pv = 0; pv < parent_values.size(); pv++) {
                if (parent_values[pv] == parent_value) {
                    parent_value_idx = pv;
                    break;
                }
            }
            parent_config.push_back(parent_value_idx);
        }
        
        // Add count
        if (counts[i].find(parent_config) == counts[i].end()) {
            counts[i][parent_config] = vector<double>(values.size(), 0.0);
        }
        counts[i][parent_config][value_idx] += weight;
    }
}

void e_step(network& net, const vector<vector<string>>& data,
            vector<map<vector<int>, vector<double>>>& expected_counts,
            map<string, int>& name_to_idx) {
    
    expected_counts.clear();
    expected_counts.resize(net.netSize());
    
    for (const auto& record : data) {
        // Find missing value
        int missing_idx = -1;
        for (size_t i = 0; i < record.size(); i++) {
            if (record[i] == "?") {
                missing_idx = i;
                break;
            }
        }
        
        if (missing_idx == -1) {
            // Complete record
            add_complete_record_counts(net, record, expected_counts, 
                                       name_to_idx, 1.0);
        } else {
            // Incomplete record
            vector<string> record_copy = record;
            vector<double> posteriors = infer_missing_variable(net, record_copy,
                                                               missing_idx, 
                                                               name_to_idx);
            
            auto missing_node = net.get_nth_node(missing_idx);
            vector<string> possible_values = missing_node->get_values();
            
            for (size_t v = 0; v < possible_values.size(); v++) {
                vector<string> complete_record = record;
                complete_record[missing_idx] = possible_values[v];
                
                double weight = posteriors[v];
                add_complete_record_counts(net, complete_record, 
                                          expected_counts, name_to_idx, weight);
            }
        }
    }
}

// ==================== M-STEP ====================

void m_step(network& net, 
            const vector<map<vector<int>, vector<double>>>& expected_counts) {
    
    
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        int n_values = node->get_nvalues();
        vector<string> parents = node->get_Parents();
        
        // Calculate total number of parent configurations
        int num_configs = 1;
        for (const string& parent_name : parents) {
            auto parent_node = net.search_node(parent_name);
            num_configs *= parent_node->get_nvalues();
        }
        
        int cpt_size = n_values * num_configs;
        vector<float> new_cpt(cpt_size);
        
        // Initialize all CPT entries with smoothing
        for (int j = 0; j < cpt_size; j += n_values) {
            for (int k = 0; k < n_values; k++) {
                new_cpt[j + k] = SMOOTHING;  // Start with pseudocount
            }
        }
        
        // Add observed counts
        for (const auto& entry : expected_counts[i]) {
            vector<int> parent_config = entry.first;
            vector<double> value_counts = entry.second;
            
            // Compute CPT index
            int config_linear_idx = 0;
            int multiplier = 1;
            for (int p = parent_config.size() - 1; p >= 0; p--) {
                config_linear_idx += parent_config[p] * multiplier;
                multiplier *= net.search_node(parents[p])->get_nvalues();
            }
            
            int cpt_base = config_linear_idx * n_values;
            
            // Add counts
            for (int v = 0; v < n_values; v++) {
                new_cpt[cpt_base + v] += value_counts[v];
            }
        }
        
        // Normalize each parent configuration
        for (int config = 0; config < num_configs; config++) {
            int cpt_base = config * n_values;
            double total = 0.0;
            
            for (int v = 0; v < n_values; v++) {
                total += new_cpt[cpt_base + v];
            }
            
            if (total > 0) {
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base + v] /= total;
                }
            } else {
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base + v] = 1.0 / n_values;
                }
            }
        }
        
        node->set_CPT(new_cpt);
    }
}

// ==================== MAIN EM LOOP ====================

void learn_parameters(network& net, const string& datafile) {
    vector<vector<string>> data = read_data(datafile, net);
    map<string, int> name_to_idx = create_name_to_index_map(net);
    
    cout << "Loaded " << data.size() << " records" << endl;
    
    // Better initialization from complete records
    initialize_CPTs(net, data, name_to_idx);
    
    const int MAX_ITERATIONS = 100;  // Increased
    const double CONVERGENCE_THRESHOLD = 1e-6;  // Stricter
    
    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
        cout << "Iteration " << iter + 1 << "..." << flush;
        
        // Store old CPTs
        vector<vector<float>> old_cpts;
        for (int i = 0; i < net.netSize(); i++) {
            old_cpts.push_back(net.get_nth_node(i)->get_CPT());
        }
        
        // E-STEP
        vector<map<vector<int>, vector<double>>> expected_counts;
        e_step(net, data, expected_counts, name_to_idx);
        
        // M-STEP
        m_step(net, expected_counts);
        
        // Check convergence
        double max_change = 0.0;
        for (int i = 0; i < net.netSize(); i++) {
            vector<float> new_cpt = net.get_nth_node(i)->get_CPT();
            for (size_t j = 0; j < new_cpt.size(); j++) {
                double change = fabs(new_cpt[j] - old_cpts[i][j]);
                max_change = max(max_change, change);
            }
        }
        
        cout << " Max change: " << max_change << endl;
        
        if (max_change < CONVERGENCE_THRESHOLD) {
            cout << "Converged after " << iter + 1 << " iterations" << endl;
            break;
        }
    }
}

// ==================== MAIN FUNCTION ====================

int main(int argc, char* argv[]) {
    if (argc != 3) {
        cerr << "Usage: ./learn <network.bif> <data.dat>" << endl;
        return 1;
    }
    
    string bifFile = argv[1];
    string dataFile = argv[2];
    
    cout << "=== Bayesian Network Parameter Learning ===" << endl;
    
    // Read network
    network BayesNet = read_network(bifFile.c_str());  // Convert string to const char*
    cout << "Network loaded: " << BayesNet.netSize() << " nodes" << endl;
    
    // Learn parameters
    learn_parameters(BayesNet, dataFile);
    
    // Write output
    write_network("solved_hailfinder.bif", BayesNet);
    cout << "\nOutput written to solved_hailfinder.bif" << endl;
    
    return 0;
}
