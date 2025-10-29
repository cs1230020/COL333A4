#define BN_LIB
#include "startup_code.cpp"
#include <cmath>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <vector>
#include <string>
#include <iostream>
#include <numeric>

using namespace std;
const double CONVERGENCE_THRESHOLD = 1e-6;  // Tighter threshold (was 1e-4)
const int MIN_ITERATIONS = 10;  // Don't stop too early
double prev_avg_change = 1.0; 
const double SMOOTHING = 0.48;  // Laplace smoothing parameter

// NEW STRUCTURES: Parent-child relationships (MOVED TO TOP)
struct NetworkStructure {
    vector<vector<int>> children;        // children[i] = list of children of node i
    vector<vector<int>> parent_indices;  // parent_indices[i] = indices of parents of node i
    vector<int> node_n_values;           // Cache number of values per node
    vector<int> parent_config_multipliers; // Pre-computed multipliers for CPT indexing
};

// PHASE 1 OPTIMIZATION: CPT Index Cache
struct CPTIndexCache {
    vector<vector<int>> node_cpt_bases;  // node_cpt_bases[node_id][record_id] = CPT base index
    vector<int> parent_value_multipliers; // Multipliers for fast index calculation
    
    void precompute_for_data(network& net, const vector<vector<int>>& data, 
                             const NetworkStructure& structure,
                             unordered_map<string, int>& name_to_idx);
    
    inline int get_cached_index(int node_id, int record_id) const {
        return node_cpt_bases[node_id][record_id];
    }
};

// Forward declarations
void add_complete_record_counts(network& net, 
                                const vector<int>& record,  
                                vector<vector<double>>& counts,
                                unordered_map<string, int>& name_to_idx,
                                const NetworkStructure& structure,
                                double weight);
vector<double> infer_missing_variable(network& net, 
                                       const vector<int>& record, 
                                       int missing_idx,
                                       unordered_map<string, int>& name_to_idx,
                                       const NetworkStructure& structure);

// ==================== HELPER FUNCTIONS ====================

// Create mapping from variable name to index (using unordered_map for O(1) lookup)
unordered_map<string, int> create_name_to_index_map(network& net) {
    unordered_map<string, int> name_to_idx;
    name_to_idx.reserve(net.netSize());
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
NetworkStructure precompute_network_structure(network& net, unordered_map<string, int>& name_to_idx) {
    NetworkStructure structure;
    int n = net.netSize();
    
    structure.children.resize(n);
    structure.parent_indices.resize(n);
    structure.node_n_values.resize(n);
    
    for (int i = 0; i < n; i++) {
        auto node = net.get_nth_node(i);
        vector<string> parents = node->get_Parents();
        
        // Cache number of values
        structure.node_n_values[i] = node->get_nvalues();
        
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
                     unordered_map<string, int>& name_to_idx,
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
            add_complete_record_counts(net, record, counts, name_to_idx, structure, 1.0);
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

// PHASE 1 OPTIMIZATION: Fast CPT index calculation using pre-computed structure
inline int get_cpt_index_fast(int node_id, const vector<int>& record,
                               const NetworkStructure& structure) {
    const vector<int>& parent_indices = structure.parent_indices[node_id];
    
    if (parent_indices.empty()) {
        return 0;
    }
    
    int config_idx = 0;
    int multiplier = 1;
    
    // Iterate backwards through parents
    for (int p = parent_indices.size() - 1; p >= 0; p--) {
        int parent_idx = parent_indices[p];
        int value_idx = record[parent_idx];
        
        config_idx += value_idx * multiplier;
        multiplier *= structure.node_n_values[parent_idx];
    }
    
    return config_idx * structure.node_n_values[node_id];
}

// Legacy function for compatibility
int get_cpt_index(Graph_Node* node, const vector<int>& record,
                  network& net, unordered_map<string, int>& name_to_idx) {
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

// PHASE 1 OPTIMIZATION: Inline probability lookup
inline double get_probability_fast(int node_id, int value_idx, 
                                    const vector<int>& record,
                                    const vector<float>& cpt,
                                    const NetworkStructure& structure) {
    int cpt_base = get_cpt_index_fast(node_id, record, structure);
    return cpt[cpt_base + value_idx];
}

double get_probability(Graph_Node* node, int value_idx, 
                       const vector<int>& record,
                       network& net, unordered_map<string, int>& name_to_idx) {
    vector<float> cpt = node->get_CPT();
    int cpt_base = get_cpt_index(node, record, net, name_to_idx);
    return cpt[cpt_base + value_idx];
}

// ==================== INFERENCE ====================

double compute_joint_log_probability(network& net, vector<int>& assignment,
                                      unordered_map<string, int>& name_to_idx) {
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

// OPTIMIZED inference - only recompute affected nodes - PHASE 1: Use const reference
struct CPTCache {
    vector<vector<float>> cpts;
    
    void cache_all(network& net) {
        int n = net.netSize();
        cpts.clear();
        cpts.reserve(n);
        for (int i = 0; i < n; i++) {
            cpts.push_back(net.get_nth_node(i)->get_CPT());
        }
    }
    
    const vector<float>& get_cpt(int node_id) const {
        return cpts[node_id];
    }
};

// Optimized inference with CPT cache
vector<double> infer_missing_variable_cached(network& net, 
                                            const vector<int>& record,
                                            int missing_idx,
                                            const NetworkStructure& structure,
                                            const CPTCache& cpt_cache) {
    int n_values = structure.node_n_values[missing_idx];
    const vector<float>& missing_cpt = cpt_cache.get_cpt(missing_idx);
    
    vector<double> log_probabilities(n_values);
    
    double log_prob_fixed = 0.0;
    const double MIN_PROB = 1e-10;
    
    // Pre-fetch children CPTs
    vector<const vector<float>*> children_cpt_ptrs;
    children_cpt_ptrs.reserve(structure.children[missing_idx].size());
    for (int child_idx : structure.children[missing_idx]) {
        children_cpt_ptrs.push_back(&cpt_cache.get_cpt(child_idx));
    }
    
    // Compute fixed part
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
        
        const vector<float>& cpt = cpt_cache.get_cpt(i);
        int value_idx = record[i];
        
        double local_prob = get_probability_fast(i, value_idx, record, cpt, structure);
        if (local_prob < MIN_PROB) local_prob = MIN_PROB;
        log_prob_fixed += log(local_prob);
    }
    
    // Compute varying part
    for (int v = 0; v < n_values; v++) {
        double log_prob_varying = 0.0;
        
        vector<int> complete_record = record;
        complete_record[missing_idx] = v;
        
        double prob_missing = get_probability_fast(missing_idx, v, complete_record, 
                                                   missing_cpt, structure);
        if (prob_missing < MIN_PROB) prob_missing = MIN_PROB;
        log_prob_varying += log(prob_missing);
        
        // Children
        for (size_t child_num = 0; child_num < structure.children[missing_idx].size(); child_num++) {
            int child_idx = structure.children[missing_idx][child_num];
            int child_value_idx = record[child_idx];
            const vector<float>& child_cpt = *children_cpt_ptrs[child_num];
            
            double prob_child = get_probability_fast(child_idx, child_value_idx,
                                                     complete_record, 
                                                     child_cpt, structure);
            if (prob_child < MIN_PROB) prob_child = MIN_PROB;
            log_prob_varying += log(prob_child);
        }
        
        log_probabilities[v] = log_prob_fixed + log_prob_varying;
    }
    
    // Normalize (same as before)
    double log_normalizer = log_sum_exp(log_probabilities);
    
    vector<double> probabilities(n_values);
    for (int v = 0; v < n_values; v++) {
        double log_prob = log_probabilities[v] - log_normalizer;
        probabilities[v] = exp(log_prob);
        
        if (probabilities[v] < MIN_PROB) probabilities[v] = MIN_PROB;
        if (probabilities[v] > 1.0) probabilities[v] = 1.0;
    }
    
    double sum = accumulate(probabilities.begin(), probabilities.end(), 0.0);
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
                                unordered_map<string, int>& name_to_idx,
                                const NetworkStructure& structure,
                                double weight) {
    for (int i = 0; i < net.netSize(); i++) {
        int value_idx = record[i];
        int cpt_base = get_cpt_index_fast(i, record, structure);
        counts[i][cpt_base + value_idx] += weight;
    }
}

void e_step_optimized(network& net, const vector<vector<int>>& data,
                      vector<vector<double>>& expected_counts,
                      const NetworkStructure& structure,
                      const CPTCache& cpt_cache) {
    
    expected_counts.resize(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        int cpt_size = cpt_cache.get_cpt(i).size();
        expected_counts[i].assign(cpt_size, 0.0);
    }
    
    // Process complete records separately for efficiency
    for (const auto& record : data) {
        int missing_idx = -1;
        for (size_t i = 0; i < record.size(); i++) {
            if (record[i] == -1) {
                missing_idx = i;
                break;
            }
        }
        
        if (missing_idx == -1) {
            // Complete record - direct counting
            for (int i = 0; i < net.netSize(); i++) {
                int value_idx = record[i];
                int cpt_base = get_cpt_index_fast(i, record, structure);
                expected_counts[i][cpt_base + value_idx] += 1.0;
            }
        } else {
            // Incomplete record - use inference
            vector<double> posteriors = infer_missing_variable_cached(net, record,
                                                                     missing_idx, 
                                                                     structure,
                                                                     cpt_cache);
            
            int n_values = structure.node_n_values[missing_idx];
            
            for (int v = 0; v < n_values; v++) {
                vector<int> complete_record = record;
                complete_record[missing_idx] = v;
                
                double weight = posteriors[v];
                
                // Inline the counting for better performance
                for (int i = 0; i < net.netSize(); i++) {
                    int value_idx = complete_record[i];
                    int cpt_base = get_cpt_index_fast(i, complete_record, structure);
                    expected_counts[i][cpt_base + value_idx] += weight;
                }
            }
        }
    }
}

// ==================== M-STEP ====================
struct VectorizedCPT {
    vector<double> data;
    int n_values;
    int n_configs;
    
    VectorizedCPT(int nv, int nc) : n_values(nv), n_configs(nc) {
        data.resize(nv * nc, 0.0);
    }
    
    // Fast batch normalization
    void normalize_all_configs() {
        for (int config = 0; config < n_configs; config++) {
            int base = config * n_values;
            double sum = 0.0;
            
            // Unroll loop for better performance
            int i = 0;
            for (; i + 3 < n_values; i += 4) {
                sum += data[base + i] + data[base + i + 1] + 
                       data[base + i + 2] + data[base + i + 3];
            }
            for (; i < n_values; i++) {
                sum += data[base + i];
            }
            
            if (sum > 0) {
                double inv_sum = 1.0 / sum;
                i = 0;
                for (; i + 3 < n_values; i += 4) {
                    data[base + i] *= inv_sum;
                    data[base + i + 1] *= inv_sum;
                    data[base + i + 2] *= inv_sum;
                    data[base + i + 3] *= inv_sum;
                }
                for (; i < n_values; i++) {
                    data[base + i] *= inv_sum;
                }
            }
        }
    }
};
void m_step_optimized(network& net, 
                      const vector<vector<double>>& expected_counts,
                      const NetworkStructure& structure) {
    
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        int n_values = structure.node_n_values[i];
        
        // Calculate number of parent configurations efficiently
        int num_configs = 1;
        const vector<int>& parent_indices = structure.parent_indices[i];
        for (int parent_idx : parent_indices) {
            num_configs *= structure.node_n_values[parent_idx];
        }
        
        int cpt_size = n_values * num_configs;
        vector<float> new_cpt(cpt_size);
        
        // Process all configurations in a cache-friendly manner
        for (int config = 0; config < num_configs; config++) {
            int base_idx = config * n_values;
            double sum = 0.0;
            
            // First pass: Add smoothing and calculate sum
            // Unroll by 4 for better performance
            int v = 0;
            for (; v + 3 < n_values; v += 4) {
                new_cpt[base_idx + v] = SMOOTHING + expected_counts[i][base_idx + v];
                new_cpt[base_idx + v + 1] = SMOOTHING + expected_counts[i][base_idx + v + 1];
                new_cpt[base_idx + v + 2] = SMOOTHING + expected_counts[i][base_idx + v + 2];
                new_cpt[base_idx + v + 3] = SMOOTHING + expected_counts[i][base_idx + v + 3];
                
                sum += new_cpt[base_idx + v] + new_cpt[base_idx + v + 1] + 
                       new_cpt[base_idx + v + 2] + new_cpt[base_idx + v + 3];
            }
            
            // Handle remaining elements
            for (; v < n_values; v++) {
                new_cpt[base_idx + v] = SMOOTHING + expected_counts[i][base_idx + v];
                sum += new_cpt[base_idx + v];
            }
            
            // Second pass: Normalize (with reciprocal multiplication)
            if (sum > 0) {
                float inv_sum = 1.0f / sum;
                v = 0;
                
                // Unroll by 4
                for (; v + 3 < n_values; v += 4) {
                    new_cpt[base_idx + v] *= inv_sum;
                    new_cpt[base_idx + v + 1] *= inv_sum;
                    new_cpt[base_idx + v + 2] *= inv_sum;
                    new_cpt[base_idx + v + 3] *= inv_sum;
                }
                
                // Handle remaining
                for (; v < n_values; v++) {
                    new_cpt[base_idx + v] *= inv_sum;
                }
            } else {
                // Uniform distribution if sum is 0
                float uniform_prob = 1.0f / n_values;
                for (int v = 0; v < n_values; v++) {
                    new_cpt[base_idx + v] = uniform_prob;
                }
            }
        }
        
        node->set_CPT(new_cpt);
    }
}

// ==================== MAIN EM LOOP ====================
void enhanced_initialize_CPTs(network& net, 
                             const vector<vector<int>>& data,
                             unordered_map<string, int>& name_to_idx,
                             const NetworkStructure& structure) {
    
    cout << "Enhanced initialization with variance analysis..." << flush;
    
    // Step 1: Compute empirical statistics for each node
    vector<vector<double>> counts(net.netSize());
    vector<vector<double>> variance_stats(net.netSize());
    
    for (int i = 0; i < net.netSize(); i++) {
        int cpt_size = net.get_nth_node(i)->get_CPT().size();
        counts[i].resize(cpt_size, 0.0);
        variance_stats[i].resize(structure.node_n_values[i], 0.0);
    }
    
    // Count from complete records
    int complete_count = 0;
    vector<vector<int>> complete_records;
    
    for (const auto& record : data) {
        bool is_complete = true;
        for (int val : record) {
            if (val == -1) {
                is_complete = false;
                break;
            }
        }
        
        if (is_complete) {
            complete_count++;
            complete_records.push_back(record);
            add_complete_record_counts(net, record, counts, name_to_idx, structure, 1.0);
            
            // Track value frequencies for variance
            for (int i = 0; i < net.netSize(); i++) {
                variance_stats[i][record[i]] += 1.0;
            }
        }
    }
    
    cout << " (" << complete_count << " complete records)" << endl;
    
    // Step 2: Compute entropy/variance for each node
    vector<double> node_entropy(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        int n_values = structure.node_n_values[i];
        double entropy = 0.0;
        double total = accumulate(variance_stats[i].begin(), variance_stats[i].end(), 0.0);
        
        if (total > 0) {
            for (int v = 0; v < n_values; v++) {
                double p = variance_stats[i][v] / total;
                if (p > 1e-10) {
                    entropy -= p * log(p);
                }
            }
        }
        node_entropy[i] = entropy / log(n_values);  // Normalize to [0,1]
    }
    
    // Step 3: Set CPTs with variance-based smoothing
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        int n_values = structure.node_n_values[i];
        vector<string> parents = node->get_Parents();
        
        // Adaptive smoothing based on node entropy
        // High entropy (uniform) -> less smoothing needed
        // Low entropy (peaked) -> more smoothing to avoid overfitting
        double node_smoothing = SMOOTHING * (2.0 - node_entropy[i]);
        
        int num_parent_configs = 1;
        if (!parents.empty()) {
            for (const string& parent_name : parents) {
                auto parent_node = net.search_node(parent_name);
                num_parent_configs *= parent_node->get_nvalues();
            }
        }
        
        int cpt_size = n_values * num_parent_configs;
        vector<float> new_cpt(cpt_size);
        
        // For each parent configuration
        for (int config = 0; config < num_parent_configs; config++) {
            int cpt_base = config * n_values;
            double total_for_config = 0.0;
            
            // Count how many samples we have for this configuration
            double config_count = 0.0;
            for (int v = 0; v < n_values; v++) {
                config_count += counts[i][cpt_base + v];
            }
            
            // Further adjust smoothing based on sample size for this config
            double final_smoothing = node_smoothing;
            if (config_count < 10) {
                final_smoothing *= 2.0;  // More smoothing for rare configs
            } else if (config_count > 100) {
                final_smoothing *= 0.5;  // Less smoothing for common configs
            }
            
            // Apply smoothing and normalize
            for (int v = 0; v < n_values; v++) {
                new_cpt[cpt_base + v] = counts[i][cpt_base + v] + final_smoothing;
                total_for_config += new_cpt[cpt_base + v];
            }
            
            if (total_for_config > 0) {
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base + v] /= total_for_config;
                }
            }
        }
        
        node->set_CPT(new_cpt);
    }
}
void learn_parameters(network& net, const string& datafile) {
    unordered_map<string, int> name_to_idx = create_name_to_index_map(net);
    NetworkStructure structure = precompute_network_structure(net, name_to_idx);
    vector<map<string, int>> value_to_int_maps = create_value_to_int_maps(net);
    
    vector<vector<int>> data = read_data(datafile, net, value_to_int_maps);
    
    cout << "Loaded " << data.size() << " records" << endl;
    
    // Create CPT cache
    CPTCache cpt_cache;
    
    enhanced_initialize_CPTs(net, data, name_to_idx, structure);
    const int MAX_ITERATIONS = 100;
    const double CONVERGENCE_THRESHOLD = 1e-4;
    
    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
        cout << "Iteration " << iter + 1 << "..." << flush;
        
        // IMPORTANT: Cache all CPTs at the beginning of each iteration
        cpt_cache.cache_all(net);
        
        vector<vector<float>> old_cpts;
        for (int i = 0; i < net.netSize(); i++) {
            old_cpts.push_back(cpt_cache.get_cpt(i));  // Use cached version
        }
        
        vector<vector<double>> expected_counts;
        e_step_optimized(net, data, expected_counts, structure, cpt_cache);
        m_step_optimized(net, expected_counts, structure);
        
        double max_change = 0.0;
        double sum_change = 0.0;
        int n_params = 0;

        for (int i = 0; i < net.netSize(); i++) {
            vector<float> new_cpt = net.get_nth_node(i)->get_CPT();
            for (size_t j = 0; j < new_cpt.size(); j++) {
                double change = fabs(new_cpt[j] - old_cpts[i][j]);
                max_change = max(max_change, change);
                sum_change += change;
                n_params++;
            }
        }

        double avg_change = sum_change / n_params;
        double change_ratio = (prev_avg_change > 0) ? avg_change / prev_avg_change : 1.0;

        cout << " Max: " << scientific << setprecision(6) << max_change 
             << " Avg: " << avg_change 
             << " Ratio: " << fixed << setprecision(3) << change_ratio << endl;

        // Multiple convergence criteria
        bool converged = false;
        if (iter >= MIN_ITERATIONS) {
            if (max_change < CONVERGENCE_THRESHOLD && avg_change < CONVERGENCE_THRESHOLD/10) {
                converged = true;
                cout << "Converged: parameters stable" << endl;
            } else if (change_ratio > 0.95 && change_ratio < 1.05 && avg_change < 1e-5) {
                converged = true;
                cout << "Converged: change ratio plateaued" << endl;
            }
        }

        prev_avg_change = avg_change;

        if (converged) {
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