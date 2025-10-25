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

// NEW STRUCTURES: Parent-child relationships (MOVED TO TOP)
struct NetworkStructure {
    vector<vector<int>> children;        // children[i] = list of children of node i
    vector<vector<int>> parent_indices;  // parent_indices[i] = indices of parents of node i
};

// Forward declarations
void add_complete_record_counts(network& net, 
                                const vector<int>& record,  
                                vector<vector<double>>& counts,
                                map<string, int>& name_to_idx,
                                double weight);
vector<double> infer_missing_variable(network& net, 
                                       vector<int>& record, 
                                       int missing_idx,
                                       map<string, int>& name_to_idx,
                                       const NetworkStructure& structure);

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

// NEW FUNCTION: Create value-to-integer mappings for all nodes
vector<map<string, int>> create_value_to_int_maps(network& net) {
    vector<map<string, int>> value_to_int_maps(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        vector<string> values = node->get_values();
        for (int v = 0; v < (int)values.size(); v++) {
            value_to_int_maps[i][values[v]] = v;
        }
    }
    return value_to_int_maps;
}

// NEW FUNCTION: Pre-compute network structure
NetworkStructure precompute_network_structure(network& net, map<string, int>& name_to_idx) {
    NetworkStructure structure;
    int n = net.netSize();
    
    structure.children.resize(n);
    structure.parent_indices.resize(n);
    
    for (int i = 0; i < n; i++) {
        auto node = net.get_nth_node(i);
        vector<string> parents = node->get_Parents();
        
        // Store parent indices
        for (const string& parent_name : parents) {
            int parent_idx = name_to_idx[parent_name];
            structure.parent_indices[i].push_back(parent_idx);
            
            // Add this node as a child of the parent
            structure.children[parent_idx].push_back(i);
        }
    }
    
    return structure;
}

// Read data from file and convert to integers
vector<vector<int>> read_data(const string& filename, network& net,
                               const vector<map<string, int>>& value_to_int_maps) {
    vector<vector<int>> int_data;
    ifstream file(filename);
    
    if (!file.is_open()) {
        cerr << "Error: Cannot open " << filename << endl;
        return int_data;
    }
    
    string line;
    int line_num = 0;
    while (getline(file, line)) {
        line_num++;
        
        // Trim whitespace
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == string::npos) continue;
        size_t last = line.find_last_not_of(" \t\r\n");
        line = line.substr(first, (last - first + 1));
        
        if (line.empty()) continue;
        
        vector<string> string_record;
        size_t pos = 0;
        
        // Parse each field
        while (pos < line.length()) {
            while (pos < line.length() && (line[pos] == ' ' || line[pos] == ',' || line[pos] == '\t')) {
                pos++;
            }
            
            if (pos >= line.length()) break;
            
            string value;
            
            if (line[pos] == '"') {
                pos++;
                while (pos < line.length() && line[pos] != '"') {
                    value += line[pos++];
                }
                if (pos < line.length()) pos++;
            } else {
                while (pos < line.length() && line[pos] != ' ' && line[pos] != ',' && line[pos] != '\t') {
                    value += line[pos++];
                }
            }
            
            if (!value.empty()) {
                string_record.push_back(value);
            }
        }
        
        // Convert string record to integer record
        if (string_record.size() == (size_t)net.netSize()) {
            vector<int> int_record(net.netSize());
            for (int i = 0; i < net.netSize(); i++) {
                if (string_record[i] == "?") {
                    int_record[i] = -1;
                } else {
                    int_record[i] = value_to_int_maps[i].at(string_record[i]);
                }
            }
            int_data.push_back(int_record);
        } else if (!string_record.empty()) {
            if (line_num <= 3) {
                cerr << "Warning line " << line_num << ": Got " << string_record.size() 
                     << " fields, expected " << net.netSize() << endl;
            }
        }
    }
    
    file.close();
    
    if (int_data.empty()) {
        cerr << "ERROR: No valid records loaded from " << filename << "!" << endl;
    }
    
    return int_data;
}

// ==================== INITIALIZATION ====================
void initialize_CPTs(network& net, 
                     const vector<vector<int>>& data,
                     map<string, int>& name_to_idx,
                     const NetworkStructure& structure) {  // ADD structure parameter

    cout << "Initializing CPTs from complete records..." << flush;

    // STEP 1: Count from complete records only
    vector<vector<double>> counts(net.netSize());
    int complete_record_count = 0;
    for (int i = 0; i < net.netSize(); i++) {
        int cpt_size = net.get_nth_node(i)->get_CPT().size();
        counts[i].resize(cpt_size, 0.0);
    }

    for (const auto& record : data) {
        bool is_complete = true;
        for (int val : record) {
            if (val == -1) {
                is_complete = false;
                break;
            }
        }

        if (is_complete) {
            complete_record_count++;
            // Use your existing helper function to add counts for this record
            add_complete_record_counts(net, record, counts, name_to_idx, 1.0);
        }
    }
    cout << " (" << complete_record_count << " complete records)" << endl;


    // STEP 2: Convert counts to initial probabilities (M-Step logic)
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        int n_values = node->get_nvalues();
        vector<string> parents = node->get_Parents();

        int num_parent_configs = 1;
        if (!parents.empty()) {
            for (const string& parent_name : parents) {
                auto parent_node = net.search_node(parent_name);
                num_parent_configs *= parent_node->get_nvalues();
            }
        }

        int cpt_size = n_values * num_parent_configs;
        vector<float> new_cpt(cpt_size);

        // For each parent configuration, normalize the counts
        for (int config = 0; config < num_parent_configs; config++) {
            int cpt_base_index = config * n_values;
            double total_for_config = 0.0;

            // First pass: Add smoothing and calculate the total
            for (int v = 0; v < n_values; v++) {
                // Get the count and add smoothing
                double smoothed_count = counts[i][cpt_base_index + v] + SMOOTHING;
                new_cpt[cpt_base_index + v] = smoothed_count;
                total_for_config += smoothed_count;
            }

            // Second pass: Normalize to get probabilities
            if (total_for_config > 0) {
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base_index + v] /= total_for_config;
                }
            } else { // Should not happen with smoothing > 0, but good for safety
                 for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base_index + v] = 1.0 / n_values;
                }
            }
        }
        node->set_CPT(new_cpt);
    }
}
// ==================== CPT INDEXING ====================

int get_cpt_index(Graph_Node* node, const vector<int>& record,
                  network& net, map<string, int>& name_to_idx) {
    vector<string> parents = node->get_Parents();
    int n_values = node->get_nvalues();
    
    if (parents.empty()) {
        return 0;
    }
    
    int config_idx = 0;
    int multiplier = 1;
    
    for (int p = parents.size() - 1; p >= 0; p--) {
        string parent_name = parents[p];
        int parent_idx = name_to_idx[parent_name];
        auto parent_node = net.search_node(parent_name);
        
        int value_idx = record[parent_idx];
        
        config_idx += value_idx * multiplier;
        multiplier *= parent_node->get_nvalues();
    }
    
    return config_idx * n_values;
}

double get_probability(Graph_Node* node, int value_idx, 
                       const vector<int>& record,
                       network& net, map<string, int>& name_to_idx) {
    vector<float> cpt = node->get_CPT();
    int cpt_base = get_cpt_index(node, record, net, name_to_idx);
    return cpt[cpt_base + value_idx];
}

// ==================== INFERENCE ====================

double compute_joint_log_probability(network& net, vector<int>& assignment,
                                      map<string, int>& name_to_idx) {
    double log_prob = 0.0;
    const double MIN_PROB = 1e-10;
    
    for (int i = 0; i < net.netSize(); i++) {
        auto node_iter = net.get_nth_node(i);
        Graph_Node* node = &(*node_iter);
        
        int value_idx = assignment[i];
        
        double local_prob = get_probability(node, value_idx, assignment, 
                                            net, name_to_idx);
        
        if (local_prob < MIN_PROB) local_prob = MIN_PROB;
        log_prob += log(local_prob);
    }
    
    return log_prob;
}

double log_sum_exp(const vector<double>& log_values) {
    if (log_values.empty()) return -INFINITY;
    
    double max_val = *max_element(log_values.begin(), log_values.end());
    
    if (isinf(max_val) && max_val < 0) {
        return -INFINITY;
    }
    
    double sum = 0.0;
    for (double log_val : log_values) {
        if (!isinf(log_val)) {
            sum += exp(log_val - max_val);
        }
    }
    
    return max_val + log(sum);
}

// OPTIMIZED inference - only recompute affected nodes
vector<double> infer_missing_variable(network& net, 
                                       vector<int>& record,
                                       int missing_idx,
                                       map<string, int>& name_to_idx,
                                       const NetworkStructure& structure) {
    auto missing_node = net.get_nth_node(missing_idx);
    int n_values = missing_node->get_nvalues();
    
    vector<double> log_probabilities(n_values);
    
    // OPTIMIZATION: Compute log-prob of nodes NOT affected by missing variable
    double log_prob_fixed = 0.0;
    const double MIN_PROB = 1e-10;
    
    for (int i = 0; i < net.netSize(); i++) {
        if (i == missing_idx) continue;
        
        bool is_child = false;
        for (int child_idx : structure.children[missing_idx]) {
            if (i == child_idx) {
                is_child = true;
                break;
            }
        }
        if (is_child) continue;
        
        auto node_iter = net.get_nth_node(i);
        Graph_Node* node = &(*node_iter);
        int value_idx = record[i];
        
        double local_prob = get_probability(node, value_idx, record, net, name_to_idx);
        if (local_prob < MIN_PROB) local_prob = MIN_PROB;
        log_prob_fixed += log(local_prob);
    }
    
    // Compute varying part for each possible value
    for (int v = 0; v < n_values; v++) {
        vector<int> complete_record = record;
        complete_record[missing_idx] = v;
        
        double log_prob_varying = 0.0;
        
        // 1. Missing variable itself
        auto missing_node_iter = net.get_nth_node(missing_idx);
        Graph_Node* missing_node_ptr = &(*missing_node_iter);
        double prob_missing = get_probability(missing_node_ptr, v, complete_record, 
                                              net, name_to_idx);
        if (prob_missing < MIN_PROB) prob_missing = MIN_PROB;
        log_prob_varying += log(prob_missing);
        
        // 2. All children
        for (int child_idx : structure.children[missing_idx]) {
            auto child_node_iter = net.get_nth_node(child_idx);
            Graph_Node* child_node = &(*child_node_iter);
            int child_value_idx = record[child_idx];
            
            double prob_child = get_probability(child_node, child_value_idx, 
                                               complete_record, net, name_to_idx);
            if (prob_child < MIN_PROB) prob_child = MIN_PROB;
            log_prob_varying += log(prob_child);
        }
        
        log_probabilities[v] = log_prob_fixed + log_prob_varying;
    }
    
    double log_normalizer = log_sum_exp(log_probabilities);
    
    vector<double> probabilities(n_values);
    for (int v = 0; v < n_values; v++) {
        double log_prob = log_probabilities[v] - log_normalizer;
        probabilities[v] = exp(log_prob);
        
        if (probabilities[v] < MIN_PROB) probabilities[v] = MIN_PROB;
        if (probabilities[v] > 1.0) probabilities[v] = 1.0;
    }
    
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
                                const vector<int>& record,
                                vector<vector<double>>& counts,
                                map<string, int>& name_to_idx,
                                double weight) {
    for (int i = 0; i < net.netSize(); i++) {
        auto node_iter = net.get_nth_node(i);
        Graph_Node* node = &(*node_iter);
        int value_idx = record[i];
        
        int cpt_base = get_cpt_index(node, record, net, name_to_idx);
        
        counts[i][cpt_base + value_idx] += weight;
    }
}

void e_step(network& net, const vector<vector<int>>& data,
            vector<vector<double>>& expected_counts,
            map<string, int>& name_to_idx,
            const NetworkStructure& structure) {
    
    expected_counts.resize(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        int cpt_size = net.get_nth_node(i)->get_CPT().size();
        expected_counts[i].assign(cpt_size, 0.0);
    }
    
    for (const auto& record : data) {
        int missing_idx = -1;
        for (size_t i = 0; i < record.size(); i++) {
            if (record[i] == -1) {
                missing_idx = i;
                break;
            }
        }
        
        if (missing_idx == -1) {
            add_complete_record_counts(net, record, expected_counts, 
                                       name_to_idx, 1.0);
        } else {
            vector<int> record_copy = record;
            vector<double> posteriors = infer_missing_variable(net, record_copy,
                                                               missing_idx, 
                                                               name_to_idx,
                                                               structure);
            
            auto missing_node = net.get_nth_node(missing_idx);
            int n_values = missing_node->get_nvalues();
            
            for (int v = 0; v < n_values; v++) {
                vector<int> complete_record = record;
                complete_record[missing_idx] = v;
                
                double weight = posteriors[v];
                add_complete_record_counts(net, complete_record, 
                                          expected_counts, name_to_idx, weight);
            }
        }
    }
}

// ==================== M-STEP ====================

void m_step(network& net, 
            const vector<vector<double>>& expected_counts) {
    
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
        
        for (int j = 0; j < cpt_size; j++) {
            new_cpt[j] = SMOOTHING + expected_counts[i][j];
        }
        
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
    map<string, int> name_to_idx = create_name_to_index_map(net);
    NetworkStructure structure = precompute_network_structure(net, name_to_idx);  // COMPUTE ONCE
    vector<map<string, int>> value_to_int_maps = create_value_to_int_maps(net);
    
    vector<vector<int>> data = read_data(datafile, net, value_to_int_maps);
    
    cout << "Loaded " << data.size() << " records" << endl;
    
    initialize_CPTs(net, data, name_to_idx, structure);  // PASS structure
    
    const int MAX_ITERATIONS = 100;
    const double CONVERGENCE_THRESHOLD = 1e-4;
    
    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
        cout << "Iteration " << iter + 1 << "..." << flush;
        
        vector<vector<float>> old_cpts;
        for (int i = 0; i < net.netSize(); i++) {
            old_cpts.push_back(net.get_nth_node(i)->get_CPT());
        }
        
        vector<vector<double>> expected_counts;
        e_step(net, data, expected_counts, name_to_idx, structure);  // PASS structure
        
        m_step(net, expected_counts);
        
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
    
    network BayesNet = read_network(bifFile.c_str());
    cout << "Network loaded: " << BayesNet.netSize() << " nodes" << endl;
    
    learn_parameters(BayesNet, dataFile);
    
    write_network("solved_hailfinder.bif", BayesNet);
    cout << "\nOutput written to solved_hailfinder.bif" << endl;
    
    return 0;
}