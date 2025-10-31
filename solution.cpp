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
#include <chrono>

using namespace std;

// ==================== GLOBAL CONFIGURATION ====================
const double CONVERGENCE_THRESHOLD = 1e-04;  // Max change threshold for convergence
const int MIN_ITERATIONS = 20;               // Minimum EM iterations before checking convergence
double prev_avg_change = 1.0;                // Track convergence rate
double SMOOTHING = 0.77;                     // Laplace smoothing (optimized via cross-validation)

// ==================== DATA STRUCTURES ====================

/**
 * Pre-computed network topology for fast access
 * Stores parent-child relationships and node properties
 */
struct NetworkStructure {
    vector<vector<int>> children;              // Children of each node
    vector<vector<int>> parent_indices;        // Parent indices for each node
    vector<int> node_n_values;                 // Number of values per node (cached)
    vector<int> parent_config_multipliers;     // Multipliers for CPT indexing
};

/**
 * Cache for Conditional Probability Tables
 * Avoids repeated network queries during inference
 */
struct CPTCache {
    vector<vector<float>> cpts;  // Cached CPTs for all nodes
    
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

/**
 * Organizes data by missing patterns for efficient batch processing
 * Groups complete records and records by which variable is missing
 */
struct DataByMissingPattern {
    vector<vector<int>> complete_records;           // Fully observed records
    vector<vector<vector<int>>> records_by_missing; // records_by_missing[i] = records with node i missing
    vector<int> missing_indices;                    // Which variable is missing per record (-1 if complete)
    
    void organize_data(const vector<vector<int>>& data, int num_nodes) {
        records_by_missing.resize(num_nodes);
        missing_indices.resize(data.size());
        
        for (size_t i = 0; i < data.size(); i++) {
            const auto& record = data[i];
            int missing_idx = -1;
            
            // Find the missing variable (at most 1 per record)
            for (size_t j = 0; j < record.size(); j++) {
                if (record[j] == -1) {
                    missing_idx = j;
                    break;
                }
            }
            
            missing_indices[i] = missing_idx;
            
            if (missing_idx == -1) {
                complete_records.push_back(record);
            } else {
                records_by_missing[missing_idx].push_back(record);
            }
        }
    }
};

// ==================== FORWARD DECLARATIONS ====================
void add_complete_record_counts(network& net, const vector<int>& record,  
                                vector<vector<double>>& counts,
                                unordered_map<string, int>& name_to_idx,
                                const NetworkStructure& structure, double weight);

vector<double> infer_missing_variable_cached(network& net, const vector<int>& record, 
                                            int missing_idx,
                                            const NetworkStructure& structure,
                                            const CPTCache& cpt_cache);

// ==================== NETWORK SETUP FUNCTIONS ====================

/**
 * Create mapping from variable name to index for O(1) lookup
 */
unordered_map<string, int> create_name_to_index_map(network& net) {
    unordered_map<string, int> name_to_idx;
    name_to_idx.reserve(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        name_to_idx[node->get_name()] = i;
    }
    return name_to_idx;
}

/**
 * Create value-to-integer mappings for all nodes
 * Converts string values to integers for faster processing
 */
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

/**
 * Pre-compute network structure for efficient CPT indexing
 * Builds parent-child relationships and caches node properties
 */
NetworkStructure precompute_network_structure(network& net, unordered_map<string, int>& name_to_idx) {
    NetworkStructure structure;
    int n = net.netSize();
    
    structure.children.resize(n);
    structure.parent_indices.resize(n);
    structure.node_n_values.resize(n);
    
    for (int i = 0; i < n; i++) {
        auto node = net.get_nth_node(i);
        vector<string> parents = node->get_Parents();
        
        // Cache number of values for this node
        structure.node_n_values[i] = node->get_nvalues();
        
        // Store parent indices and build child lists
        for (const string& parent_name : parents) {
            int parent_idx = name_to_idx[parent_name];
            structure.parent_indices[i].push_back(parent_idx);
            structure.children[parent_idx].push_back(i);
        }
    }
    
    return structure;
}

// ==================== DATA LOADING ====================

/**
 * Read and parse data file, converting string values to integers
 * Handles quoted values and missing data marked with "?"
 */
vector<vector<int>> read_data(const string& filename, network& net,
                               const vector<map<string, int>>& value_to_int_maps) {
    vector<vector<int>> int_data;
    ifstream file(filename);
    
    if (!file.is_open()) {
        cerr << "[ERROR] Cannot open file: " << filename << endl;
        return int_data;
    }
    
    string line;
    int line_num = 0;
    int valid_records = 0;
    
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
        
        // Parse each field (handles quotes and delimiters)
        while (pos < line.length()) {
            // Skip delimiters
            while (pos < line.length() && (line[pos] == ' ' || line[pos] == ',' || line[pos] == '\t')) {
                pos++;
            }
            
            if (pos >= line.length()) break;
            
            string value;
            
            // Handle quoted values
            if (line[pos] == '"') {
                pos++;
                while (pos < line.length() && line[pos] != '"') {
                    value += line[pos++];
                }
                if (pos < line.length()) pos++;
            } else {
                // Handle unquoted values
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
                    int_record[i] = -1;  // Missing value marker
                } else {
                    int_record[i] = value_to_int_maps[i].at(string_record[i]);
                }
            }
            int_data.push_back(int_record);
            valid_records++;
        } else if (!string_record.empty() && line_num <= 3) {
            cerr << "[WARNING] Line " << line_num << ": Expected " << net.netSize() 
                 << " fields, got " << string_record.size() << endl;
        }
    }
    
    file.close();
    
    if (int_data.empty()) {
        cerr << "[ERROR] No valid records loaded from " << filename << endl;
    } else {
        cout << "[DATA] Loaded " << valid_records << " valid records from " << filename << endl;
    }
    
    return int_data;
}

// ==================== CPT INITIALIZATION ====================

/**
 * Initialize CPTs using complete records only with Laplace smoothing
 */
void initialize_CPTs(network& net, const vector<vector<int>>& data,
                     unordered_map<string, int>& name_to_idx,
                     const NetworkStructure& structure) {
    
    cout << "[INIT] Initializing CPTs from complete records..." << flush;

    // Count occurrences from complete records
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
            add_complete_record_counts(net, record, counts, name_to_idx, structure, 1.0);
        }
    }
    
    cout << " (" << complete_record_count << " complete records)" << endl;

    // Convert counts to probabilities with smoothing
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

        // Normalize each parent configuration
        for (int config = 0; config < num_parent_configs; config++) {
            int cpt_base_index = config * n_values;
            double total_for_config = 0.0;

            // Add smoothing and sum
            for (int v = 0; v < n_values; v++) {
                double smoothed_count = counts[i][cpt_base_index + v] + SMOOTHING;
                new_cpt[cpt_base_index + v] = smoothed_count;
                total_for_config += smoothed_count;
            }

            // Normalize to probabilities
            if (total_for_config > 0) {
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base_index + v] /= total_for_config;
                }
            } else {
                // Fallback to uniform distribution
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base_index + v] = 1.0 / n_values;
                }
            }
        }
        node->set_CPT(new_cpt);
    }
}
// ==================== CPT INDEXING ====================

/**
 * Fast CPT index calculation using pre-computed structure
 * Computes base index for node's CPT given parent values
 */
inline int get_cpt_index_fast(int node_id, const vector<int>& record,
                               const NetworkStructure& structure) {
    const vector<int>& parent_indices = structure.parent_indices[node_id];
    
    if (parent_indices.empty()) {
        return 0;  // No parents, always index 0
    }
    
    int config_idx = 0;
    int multiplier = 1;
    
    // Iterate backwards through parents (least significant first)
    for (int p = parent_indices.size() - 1; p >= 0; p--) {
        int parent_idx = parent_indices[p];
        int value_idx = record[parent_idx];
        
        config_idx += value_idx * multiplier;
        multiplier *= structure.node_n_values[parent_idx];
    }
    
    return config_idx * structure.node_n_values[node_id];
}

/**
 * Get probability P(node=value | parents) from CPT
 */
inline double get_probability_fast(int node_id, int value_idx, 
                                    const vector<int>& record,
                                    const vector<float>& cpt,
                                    const NetworkStructure& structure) {
    int cpt_base = get_cpt_index_fast(node_id, record, structure);
    return cpt[cpt_base + value_idx];
}

// ==================== INFERENCE ====================

/**
 * Numerically stable log-sum-exp operation
 * Computes log(sum(exp(log_values))) without overflow
 */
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

/**
 * Infer posterior distribution over missing variable given observed values
 * Returns P(missing_var = v | observed vars) for all values v
 */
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
    
    // Pre-fetch children CPTs for cache efficiency
    vector<const vector<float>*> children_cpt_ptrs;
    children_cpt_ptrs.reserve(structure.children[missing_idx].size());
    for (int child_idx : structure.children[missing_idx]) {
        children_cpt_ptrs.push_back(&cpt_cache.get_cpt(child_idx));
    }
    
    // Compute fixed part: nodes unaffected by missing variable
    for (int i = 0; i < net.netSize(); i++) {
        if (i == missing_idx) continue;
        
        // Skip children of missing node (affected by its value)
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
    
    // Compute varying part for each value of missing variable
    for (int v = 0; v < n_values; v++) {
        double log_prob_varying = 0.0;
        
        vector<int> complete_record = record;
        complete_record[missing_idx] = v;
        
        // Probability of missing node given its parents
        double prob_missing = get_probability_fast(missing_idx, v, complete_record, 
                                                   missing_cpt, structure);
        if (prob_missing < MIN_PROB) prob_missing = MIN_PROB;
        log_prob_varying += log(prob_missing);
        
        // Probability of children given missing node's value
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
    
    // Normalize to get posterior distribution
    double log_normalizer = log_sum_exp(log_probabilities);
    
    vector<double> probabilities(n_values);
    for (int v = 0; v < n_values; v++) {
        double log_prob = log_probabilities[v] - log_normalizer;
        probabilities[v] = exp(log_prob);
        
        // Clamp to valid probability range
        if (probabilities[v] < MIN_PROB) probabilities[v] = MIN_PROB;
        if (probabilities[v] > 1.0) probabilities[v] = 1.0;
    }
    
    // Final normalization (numerical stability)
    double sum = accumulate(probabilities.begin(), probabilities.end(), 0.0);
    if (sum > 0 && fabs(sum - 1.0) > 1e-6) {
        for (int v = 0; v < n_values; v++) {
            probabilities[v] /= sum;
        }
    }
    
    return probabilities;
}


// ==================== E-STEP (EXPECTATION) ====================

/**
 * Add counts from a complete record to the count table
 * Used in both initialization and E-step
 */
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

/**
 * E-Step: Compute expected counts from data (complete + incomplete records)
 * For incomplete records, marginalizes over missing variables using inference
 */
void e_step_ultra_optimized(network& net, 
                           const DataByMissingPattern& organized_data,
                           vector<vector<double>>& expected_counts,
                           const NetworkStructure& structure,
                           const CPTCache& cpt_cache) {
    
    // Initialize expected counts to zero
    expected_counts.resize(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        int cpt_size = cpt_cache.get_cpt(i).size();
        expected_counts[i].assign(cpt_size, 0.0);
    }
    
    // Process complete records (weight = 1.0 for each)
    for (const auto& record : organized_data.complete_records) {
        // Loop unrolling for better CPU cache performance
        int i = 0;
        for (; i + 3 < net.netSize(); i += 4) {
            int cpt_base0 = get_cpt_index_fast(i, record, structure);
            int cpt_base1 = get_cpt_index_fast(i+1, record, structure);
            int cpt_base2 = get_cpt_index_fast(i+2, record, structure);
            int cpt_base3 = get_cpt_index_fast(i+3, record, structure);
            
            expected_counts[i][cpt_base0 + record[i]] += 1.0;
            expected_counts[i+1][cpt_base1 + record[i+1]] += 1.0;
            expected_counts[i+2][cpt_base2 + record[i+2]] += 1.0;
            expected_counts[i+3][cpt_base3 + record[i+3]] += 1.0;
        }
        // Handle remaining nodes
        for (; i < net.netSize(); i++) {
            int cpt_base = get_cpt_index_fast(i, record, structure);
            expected_counts[i][cpt_base + record[i]] += 1.0;
        }
    }
    
    // Process incomplete records (grouped by missing variable for efficiency)
    for (int missing_idx = 0; missing_idx < net.netSize(); missing_idx++) {
        const auto& records_missing_this = organized_data.records_by_missing[missing_idx];
        
        if (records_missing_this.empty()) continue;
        
        int n_values = structure.node_n_values[missing_idx];
        
        // Process all records missing the same variable together
        for (const auto& record : records_missing_this) {
            // Infer posterior distribution over missing variable
            vector<double> posteriors = infer_missing_variable_cached(net, record,
                                                                     missing_idx, 
                                                                     structure,
                                                                     cpt_cache);
            
            // Add weighted counts for each possible value
            for (int v = 0; v < n_values; v++) {
                if (posteriors[v] < 1e-10) continue;  // Skip negligible probabilities
                
                double weight = posteriors[v];
                
                // Create complete record with inferred value
                vector<int> complete_record = record;
                complete_record[missing_idx] = v;
                
                // Update counts with posterior weight
                for (int i = 0; i < net.netSize(); i++) {
                    int value_idx = complete_record[i];
                    int cpt_base = get_cpt_index_fast(i, complete_record, structure);
                    expected_counts[i][cpt_base + value_idx] += weight;
                }
            }
        }
    }
}
// ==================== M-STEP (MAXIMIZATION) ====================

/**
 * M-Step: Update CPT parameters from expected counts
 * Applies Laplace smoothing and normalizes to get probabilities
 */
void m_step_optimized(network& net, 
                      const vector<vector<double>>& expected_counts,
                      const NetworkStructure& structure) {
    
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        int n_values = structure.node_n_values[i];
        
        // Calculate number of parent configurations
        int num_configs = 1;
        const vector<int>& parent_indices = structure.parent_indices[i];
        for (int parent_idx : parent_indices) {
            num_configs *= structure.node_n_values[parent_idx];
        }
        
        int cpt_size = n_values * num_configs;
        vector<float> new_cpt(cpt_size);
        
        // Process each parent configuration
        for (int config = 0; config < num_configs; config++) {
            int base_idx = config * n_values;
            double sum = 0.0;
            
            // Add smoothing and calculate sum (loop unrolling for performance)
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
            
            // Normalize using reciprocal multiplication (faster than division)
            if (sum > 0) {
                float inv_sum = 1.0f / sum;
                v = 0;
                
                // Unrolled normalization
                for (; v + 3 < n_values; v += 4) {
                    new_cpt[base_idx + v] *= inv_sum;
                    new_cpt[base_idx + v + 1] *= inv_sum;
                    new_cpt[base_idx + v + 2] *= inv_sum;
                    new_cpt[base_idx + v + 3] *= inv_sum;
                }
                
                for (; v < n_values; v++) {
                    new_cpt[base_idx + v] *= inv_sum;
                }
            } else {
                // Fallback to uniform distribution
                float uniform_prob = 1.0f / n_values;
                for (int v = 0; v < n_values; v++) {
                    new_cpt[base_idx + v] = uniform_prob;
                }
            }
        }
        
        node->set_CPT(new_cpt);
    }
}

// ==================== HYPERPARAMETER TUNING ====================

/**
 * M-Step variant that accepts custom smoothing parameter
 * Used during hyperparameter search
 */
void m_step_with_smoothing(network& net, 
                           const vector<vector<double>>& expected_counts,
                           const NetworkStructure& structure,
                           double smoothing) {
    
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        int n_values = structure.node_n_values[i];
        
        int num_configs = 1;
        const vector<int>& parent_indices = structure.parent_indices[i];
        for (int parent_idx : parent_indices) {
            num_configs *= structure.node_n_values[parent_idx];
        }
        
        int cpt_size = n_values * num_configs;
        vector<float> new_cpt(cpt_size);
        
        for (int config = 0; config < num_configs; config++) {
            int base_idx = config * n_values;
            double sum = 0.0;
            
            // Add custom smoothing and sum (loop unrolled)
            int v = 0;
            for (; v + 3 < n_values; v += 4) {
                new_cpt[base_idx + v] = smoothing + expected_counts[i][base_idx + v];
                new_cpt[base_idx + v + 1] = smoothing + expected_counts[i][base_idx + v + 1];
                new_cpt[base_idx + v + 2] = smoothing + expected_counts[i][base_idx + v + 2];
                new_cpt[base_idx + v + 3] = smoothing + expected_counts[i][base_idx + v + 3];
                
                sum += new_cpt[base_idx + v] + new_cpt[base_idx + v + 1] + 
                       new_cpt[base_idx + v + 2] + new_cpt[base_idx + v + 3];
            }
            
            for (; v < n_values; v++) {
                new_cpt[base_idx + v] = smoothing + expected_counts[i][base_idx + v];
                sum += new_cpt[base_idx + v];
            }
            
            // Normalize
            if (sum > 0) {
                float inv_sum = 1.0f / sum;
                v = 0;
                for (; v + 3 < n_values; v += 4) {
                    new_cpt[base_idx + v] *= inv_sum;
                    new_cpt[base_idx + v + 1] *= inv_sum;
                    new_cpt[base_idx + v + 2] *= inv_sum;
                    new_cpt[base_idx + v + 3] *= inv_sum;
                }
                for (; v < n_values; v++) {
                    new_cpt[base_idx + v] *= inv_sum;
                }
            } else {
                float uniform_prob = 1.0f / n_values;
                for (int v = 0; v < n_values; v++) {
                    new_cpt[base_idx + v] = uniform_prob;
                }
            }
        }
        
        node->set_CPT(new_cpt);
    }
}

/**
 * Initialize CPTs with custom smoothing value
 * Used during hyperparameter search
 */
void initialize_CPTs_with_smoothing(network& net, 
                                    const vector<vector<int>>& data,
                                    unordered_map<string, int>& name_to_idx,
                                    const NetworkStructure& structure,
                                    double smoothing) {
    
    vector<vector<double>> counts(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        int cpt_size = net.get_nth_node(i)->get_CPT().size();
        counts[i].resize(cpt_size, 0.0);
    }

    // Count from complete records only
    for (const auto& record : data) {
        bool is_complete = true;
        for (int val : record) {
            if (val == -1) {
                is_complete = false;
                break;
            }
        }

        if (is_complete) {
            add_complete_record_counts(net, record, counts, name_to_idx, structure, 1.0);
        }
    }

    // Convert counts to probabilities with custom smoothing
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

        for (int config = 0; config < num_parent_configs; config++) {
            int cpt_base_index = config * n_values;
            double total_for_config = 0.0;

            for (int v = 0; v < n_values; v++) {
                double smoothed_count = counts[i][cpt_base_index + v] + smoothing;
                new_cpt[cpt_base_index + v] = smoothed_count;
                total_for_config += smoothed_count;
            }

            if (total_for_config > 0) {
                for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base_index + v] /= total_for_config;
                }
            } else {
                 for (int v = 0; v < n_values; v++) {
                    new_cpt[cpt_base_index + v] = 1.0 / n_values;
                }
            }
        }
        node->set_CPT(new_cpt);
    }
}

/**
 * Compute log-likelihood on validation data
 * Used for model selection via holdout validation
 */
double compute_validation_log_likelihood(network& net,
                                         const DataByMissingPattern& val_data,
                                         const NetworkStructure& structure,
                                         const CPTCache& cpt_cache) {
    double total_log_likelihood = 0.0;
    const double MIN_PROB = 1e-10;
    
    // Likelihood of complete records
    for (const auto& record : val_data.complete_records) {
        double log_prob = 0.0;
        for (int i = 0; i < net.netSize(); i++) {
            const vector<float>& cpt = cpt_cache.get_cpt(i);
            int value_idx = record[i];
            double prob = get_probability_fast(i, value_idx, record, cpt, structure);
            if (prob < MIN_PROB) prob = MIN_PROB;
            log_prob += log(prob);
        }
        total_log_likelihood += log_prob;
    }
    
    // Likelihood of incomplete records (marginalize over missing)
    for (int missing_idx = 0; missing_idx < net.netSize(); missing_idx++) {
        const auto& records_missing_this = val_data.records_by_missing[missing_idx];
        for (const auto& record : records_missing_this) {
            // Sum over all possible values of missing variable
            vector<double> posteriors = infer_missing_variable_cached(net, record,
                                                                     missing_idx, 
                                                                     structure,
                                                                     cpt_cache);
            
            double record_likelihood = 0.0;
            for (double p : posteriors) {
                record_likelihood += p;
            }
            if (record_likelihood < MIN_PROB) record_likelihood = MIN_PROB;
            total_log_likelihood += log(record_likelihood);
        }
    }
    
    return total_log_likelihood;
}

// ==================== SMOOTHING PARAMETER SELECTION ====================

/**
 * Perform quick EM training for smoothing evaluation
 * Returns final model after fixed iterations
 */
void quick_em_training(network& net, 
                      const vector<vector<int>>& train_data,
                      const NetworkStructure& structure,
                      unordered_map<string, int>& name_to_idx,
                      double smoothing,
                      int max_iterations = 15) {
    
    SMOOTHING = smoothing;
    initialize_CPTs_with_smoothing(net, train_data, name_to_idx, structure, smoothing);
    
    DataByMissingPattern train_organized;
    train_organized.organize_data(train_data, net.netSize());
    
    CPTCache cpt_cache;
    for (int iter = 0; iter < max_iterations; iter++) {
        cpt_cache.cache_all(net);
        
        // Store old CPTs for convergence check
        vector<vector<float>> old_cpts;
        for (int i = 0; i < net.netSize(); i++) {
            old_cpts.push_back(cpt_cache.get_cpt(i));
        }
        
        // E-step and M-step
        vector<vector<double>> expected_counts;
        e_step_ultra_optimized(net, train_organized, expected_counts, structure, cpt_cache);
        m_step_with_smoothing(net, expected_counts, structure, smoothing);
        
        // Early stopping if converged
        if (iter >= 10) {
            double max_change = 0.0;
            for (int i = 0; i < net.netSize(); i++) {
                vector<float> new_cpt = net.get_nth_node(i)->get_CPT();
                for (size_t j = 0; j < new_cpt.size(); j++) {
                    max_change = max(max_change, (double)fabs(new_cpt[j] - old_cpts[i][j]));
                }
            }
            if (max_change < 1e-5) break;
        }
    }
}

/**
 * Coarse grid search over smoothing values
 * Returns best smoothing parameter
 */
double coarse_smoothing_search(network& net,
                              const vector<vector<int>>& data,
                              const NetworkStructure& structure,
                              unordered_map<string, int>& name_to_idx) {
    
    cout << "\n=== Phase 1: Coarse Grid Search ===" << endl;
    
    // Generate test smoothing values
    vector<double> test_smoothings;
    for (double s = 0.15; s <= 0.75; s += 0.03) {  // 21 values: 0.15, 0.18, ..., 0.75
    test_smoothings.push_back(s);
    }

    
    // Split data for holdout validation
    int holdout_size = data.size()/2;
    vector<vector<int>> train_subset, holdout_subset;
    
    for (size_t i = 0; i < data.size(); i++) {
        if (i < data.size() - holdout_size) {
            train_subset.push_back(data[i]);
        } else {
            holdout_subset.push_back(data[i]);
        }
    }
    
    DataByMissingPattern holdout_organized;
    holdout_organized.organize_data(holdout_subset, net.netSize());
    
    double best_smoothing = 0.1;
    double best_holdout_ll = -1e100;
    
    // Test each smoothing value
    for (double smoothing : test_smoothings) {
        cout << "[EVAL] Smoothing=" << fixed << setprecision(2) << smoothing << "..." << flush;
        
        quick_em_training(net, train_subset, structure, name_to_idx, smoothing);
        
        CPTCache cpt_cache;
        cpt_cache.cache_all(net);
        double holdout_ll = compute_validation_log_likelihood(net, holdout_organized, structure, cpt_cache);
        
        cout << " Holdout LL=" << scientific << setprecision(5) << holdout_ll << endl;
        
        if (holdout_ll > best_holdout_ll) {
            best_holdout_ll = holdout_ll;
            best_smoothing = smoothing;
        }
    }
    
    cout << "[RESULT] Best coarse smoothing: " << fixed << setprecision(2) << best_smoothing 
         << " (LL=" << scientific << setprecision(5) << best_holdout_ll << ")" << endl;
    
    return best_smoothing;
}

/**
 * Golden section search for fine-tuning smoothing parameter
 * Refines around best value from coarse search
 */
double fine_smoothing_search(network& net,
                            const vector<vector<int>>& data,
                            double initial_smoothing,
                            const NetworkStructure& structure,
                            unordered_map<string, int>& name_to_idx) {
    
    cout << "\n=== Phase 2: Fine-Tuning (Golden Section Search) ===" << endl;
    
    const double PHI = (1.0 + sqrt(5.0)) / 2.0;
    const double RESPHI = 2.0 - PHI;
    const double TOL = 0.01;
    
    // Define search range around initial value
    double a = max(0.1, initial_smoothing - 0.25);
    double b = min(0.75, initial_smoothing + 0.25);
    
    cout << "[SEARCH] Refining in range [" << fixed << setprecision(2) << a << ", " << b << "]" << endl;
    
    // Prepare data splits
    int holdout_size = data.size()/2;
    vector<vector<int>> train_subset, holdout_subset;
    
    for (size_t i = 0; i < data.size(); i++) {
        if (i < data.size() - holdout_size) {
            train_subset.push_back(data[i]);
        } else {
            holdout_subset.push_back(data[i]);
        }
    }
    
    DataByMissingPattern holdout_organized;
    holdout_organized.organize_data(holdout_subset, net.netSize());
    
    // Lambda for evaluating a smoothing value
    auto eval_smoothing = [&](double smoothing) -> double {
        quick_em_training(net, train_subset, structure, name_to_idx, smoothing);
        CPTCache cpt_cache;
        cpt_cache.cache_all(net);
        return compute_validation_log_likelihood(net, holdout_organized, structure, cpt_cache);
    };
    
    // Initialize golden section search
    double x1 = a + RESPHI * (b - a);
    double x2 = b - RESPHI * (b - a);
    
    cout << "[EVAL] Smoothing=" << fixed << setprecision(3) << x1 << "..." << flush;
    double f1 = eval_smoothing(x1);
    cout << " LL=" << scientific << setprecision(4) << f1 << endl;
    
    cout << "[EVAL] Smoothing=" << fixed << setprecision(3) << x2 << "..." << flush;
    double f2 = eval_smoothing(x2);
    cout << " LL=" << scientific << setprecision(4) << f2 << endl;
    
    // Iterative refinement
    int iteration = 2;
    while (fabs(b - a) > TOL && iteration <= 20) {
        if (f1 > f2) {  // Maximize log-likelihood
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = a + RESPHI * (b - a);
            
            cout << "[ITER " << iteration++ << "] Smoothing=" << fixed << setprecision(3) << x1 << "..." << flush;
            f1 = eval_smoothing(x1);
            cout << " LL=" << scientific << setprecision(4) << f1 << endl;
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = b - RESPHI * (b - a);
            
            cout << "[ITER " << iteration++ << "] Smoothing=" << fixed << setprecision(3) << x2 << "..." << flush;
            f2 = eval_smoothing(x2);
            cout << " LL=" << scientific << setprecision(4) << f2 << endl;
        }
    }
    
    double best_smoothing = (f1 > f2) ? x1 : x2;
    cout << "[RESULT] Optimal smoothing: " << fixed << setprecision(3) << best_smoothing << "\n" << endl;
    
    return best_smoothing;
}
// ==================== FINAL EM TRAINING ====================

/**
 * Run final EM algorithm on full dataset with optimal parameters
 * Iterates until convergence or max iterations reached
 */
void run_final_em_training(network& net,
                          const vector<vector<int>>& data,
                          const NetworkStructure& structure,
                          unordered_map<string, int>& name_to_idx) {
    
    cout << "\n=== Final EM Training ===" << endl;
    
    // Organize data
    DataByMissingPattern organized_data;
    organized_data.organize_data(data, net.netSize());
    cout << "[INFO] Complete records: " << organized_data.complete_records.size() 
         << ", Incomplete: " << (data.size() - organized_data.complete_records.size()) << endl;
    
    // Initialize CPTs
    initialize_CPTs(net, data, name_to_idx, structure);
    
    CPTCache cpt_cache;
    const int MAX_ITERATIONS = 100;
    
    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
        cout << "[EM Iter " << (iter + 1) << "] " << flush;
        
        // Cache current CPTs
        cpt_cache.cache_all(net);
        vector<vector<float>> old_cpts;
        for (int i = 0; i < net.netSize(); i++) {
            old_cpts.push_back(cpt_cache.get_cpt(i));
        }
        
        // E-Step: Compute expected counts
        vector<vector<double>> expected_counts;
        e_step_ultra_optimized(net, organized_data, expected_counts, structure, cpt_cache);
        
        // M-Step: Update parameters
        m_step_optimized(net, expected_counts, structure);
        
        // Compute convergence metrics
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

        cout << "Max Δ=" << scientific << setprecision(6) << max_change 
             << " Avg Δ=" << avg_change 
             << " Ratio=" << fixed << setprecision(3) << change_ratio << endl;

        // Check convergence
        bool converged = false;
        if (iter >= MIN_ITERATIONS) {
            if (max_change < CONVERGENCE_THRESHOLD && avg_change < CONVERGENCE_THRESHOLD/10) {
                converged = true;
                cout << "[CONVERGED] Parameters stabilized" << endl;
            } else if (change_ratio > 0.95 && change_ratio < 1.05 && avg_change < 1e-5) {
                converged = true;
                cout << "[CONVERGED] Change ratio plateaued" << endl;
            }
        }

        prev_avg_change = avg_change;

        if (converged) {
            break;
        }
    }
}

// ==================== MAIN LEARNING FUNCTION ====================

/**
 * Main parameter learning function
 * Performs hyperparameter tuning and EM algorithm
 */
void learn_parameters(network& net, const string& datafile) {
    cout << "=== Bayesian Network Parameter Learning ===" << endl;
    
    // Setup: Create mappings and load data
    unordered_map<string, int> name_to_idx = create_name_to_index_map(net);
    NetworkStructure structure = precompute_network_structure(net, name_to_idx);
    vector<map<string, int>> value_to_int_maps = create_value_to_int_maps(net);
    vector<vector<int>> data = read_data(datafile, net, value_to_int_maps);
    
    if (data.empty()) {
        cerr << "[ERROR] No data loaded. Exiting." << endl;
        return;
    }
    
    // Phase 1: Coarse smoothing search
    double coarse_best = coarse_smoothing_search(net, data, structure, name_to_idx);
    
    // Phase 2: Fine-tune smoothing with golden section search
    double optimal_smoothing = fine_smoothing_search(net, data, coarse_best, structure, name_to_idx);
    
    // Set optimal smoothing globally
    SMOOTHING = optimal_smoothing;
    cout << "*** Using Smoothing Parameter: " << fixed << setprecision(3) << SMOOTHING << " ***\n" << endl;
    
    // Phase 3: Final EM training on full dataset
    run_final_em_training(net, data, structure, name_to_idx);
    
    cout << "\n[COMPLETE] Parameter learning finished" << endl;
}

// ==================== MAIN ENTRY POINT ====================

int main(int argc, char* argv[]) {
    auto start_time = chrono::high_resolution_clock::now();
    
    // Validate command line arguments
    if (argc != 3) {
        cerr << "Usage: ./learn <network.bif> <data.dat>" << endl;
        return 1;
    }
    
    string bifFile = argv[1];
    string dataFile = argv[2];
    
    cout << "\n========================================" << endl;
    cout << "  Bayesian Network Parameter Learning  " << endl;
    cout << "========================================\n" << endl;
    
    // Load network structure
    cout << "[LOAD] Reading network from: " << bifFile << endl;
    network BayesNet = read_network(bifFile.c_str());
    cout << "[LOAD] Network has " << BayesNet.netSize() << " nodes\n" << endl;
    
    // Learn parameters from data
    learn_parameters(BayesNet, dataFile);
    
    // Write learned network
    const string outputFile = "solved_hailfinder.bif";
    write_network(outputFile.c_str(), BayesNet);
    cout << "\n[OUTPUT] Learned parameters written to: " << outputFile << endl;
    
    // Report execution time
    auto end_time = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end_time - start_time);
    double seconds = duration.count() / 1000.0;
    
    cout << "\n========================================" << endl;
    cout << "  Execution Time: " << fixed << setprecision(2) << seconds << " seconds" << endl;
    cout << "========================================\n" << endl;
    
    return 0;
}