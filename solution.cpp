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

const double CONVERGENCE_THRESHOLD = 1e-04;   
const int MIN_ITERATIONS = 20;                
double prev_avg_change = 1.0;                
double SMOOTHING = 0.77;                     


struct NetworkStructure {
    vector<vector<int>> children;              
    vector<vector<int>> parent_indices;        
    vector<int> node_n_values;                 
    vector<int> parent_config_multipliers;     
};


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

struct DataByMissingPattern {
    vector<vector<int>> complete_records;          
    vector<vector<vector<int>>> records_by_missing;
    vector<int> missing_indices;                   
    
    void organize_data(const vector<vector<int>>& data, int num_nodes) {
        records_by_missing.resize(num_nodes);
        missing_indices.resize(data.size());
        
        for (size_t i = 0; i < data.size(); i++) {
            const auto& record = data[i];
            int missing_idx = -1;
            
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

void add_complete_record_counts(network& net, const vector<int>& record,  
                                vector<vector<double>>& counts,
                                unordered_map<string, int>& name_to_idx,
                                const NetworkStructure& structure, double weight);

vector<double> infer_missing_variable_cached(network& net, const vector<int>& record, 
                                            int missing_idx,
                                            const NetworkStructure& structure,
                                            const CPTCache& cpt_cache);


unordered_map<string, int> create_name_to_index_map(network& net) {
    unordered_map<string, int> name_to_idx;
    name_to_idx.reserve(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        auto node = net.get_nth_node(i);
        name_to_idx[node->get_name()] = i;
    }
    return name_to_idx;
}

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

NetworkStructure precompute_network_structure(network& net, unordered_map<string, int>& name_to_idx) {
    NetworkStructure structure;
    int n = net.netSize();
    
    structure.children.resize(n);
    structure.parent_indices.resize(n);
    structure.node_n_values.resize(n);
    
    for (int i = 0; i < n; i++) {
        auto node = net.get_nth_node(i);
        vector<string> parents = node->get_Parents();
        
        structure.node_n_values[i] = node->get_nvalues();
        
        for (const string& parent_name : parents) {
            int parent_idx = name_to_idx[parent_name];
            structure.parent_indices[i].push_back(parent_idx);
            structure.children[parent_idx].push_back(i);
        }
    }
    
    return structure;
}

vector<vector<int>> read_data(const string& filename, network& net,
                               const vector<map<string, int>>& value_to_int_maps) {
    vector<vector<int>> int_data;
    ifstream file(filename);
    
    
    string line;
    int line_num = 0;
    int valid_records = 0;
    
    while (getline(file, line)) {
        line_num++;
        
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == string::npos) continue;
        size_t last = line.find_last_not_of(" \t\r\n");
        line = line.substr(first, (last - first + 1));
        
        if (line.empty()) continue;
        
        vector<string> string_record;
        size_t pos = 0;
        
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
            valid_records++;
        } 
    }
    
    file.close();
    
    return int_data;
}

void initialize_CPTs(network& net, const vector<vector<int>>& data,
                     unordered_map<string, int>& name_to_idx,
                     const NetworkStructure& structure) {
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
                double smoothed_count = counts[i][cpt_base_index + v] + SMOOTHING;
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

inline int get_cpt_index_fast(int node_id, const vector<int>& record,
                               const NetworkStructure& structure) {
    const vector<int>& parent_indices = structure.parent_indices[node_id];
    
    if (parent_indices.empty()) {
        return 0; 
    }
    
    int config_idx = 0;
    int multiplier = 1;
    
    for (int p = parent_indices.size() - 1; p >= 0; p--) {
        int parent_idx = parent_indices[p];
        int value_idx = record[parent_idx];
        
        config_idx += value_idx * multiplier;
        multiplier *= structure.node_n_values[parent_idx];
    }
    
    return config_idx * structure.node_n_values[node_id];
}

inline double get_probability_fast(int node_id, int value_idx, 
                                    const vector<int>& record,
                                    const vector<float>& cpt,
                                    const NetworkStructure& structure) {
    int cpt_base = get_cpt_index_fast(node_id, record, structure);
    return cpt[cpt_base + value_idx];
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
    
    vector<const vector<float>*> children_cpt_ptrs;
    children_cpt_ptrs.reserve(structure.children[missing_idx].size());
    for (int child_idx : structure.children[missing_idx]) {
        children_cpt_ptrs.push_back(&cpt_cache.get_cpt(child_idx));
    }
    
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
    
    for (int v = 0; v < n_values; v++) {
        double log_prob_varying = 0.0;
        
        vector<int> complete_record = record;
        complete_record[missing_idx] = v;
        
        double prob_missing = get_probability_fast(missing_idx, v, complete_record, 
                                                   missing_cpt, structure);
        if (prob_missing < MIN_PROB) prob_missing = MIN_PROB;
        log_prob_varying += log(prob_missing);
        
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

void e_step_ultra_optimized(network& net, 
                           const DataByMissingPattern& organized_data,
                           vector<vector<double>>& expected_counts,
                           const NetworkStructure& structure,
                           const CPTCache& cpt_cache) {
    
    expected_counts.resize(net.netSize());
    for (int i = 0; i < net.netSize(); i++) {
        int cpt_size = cpt_cache.get_cpt(i).size();
        expected_counts[i].assign(cpt_size, 0.0);
    }
    
    for (const auto& record : organized_data.complete_records) {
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
        for (; i < net.netSize(); i++) {
            int cpt_base = get_cpt_index_fast(i, record, structure);
            expected_counts[i][cpt_base + record[i]] += 1.0;
        }
    }
    
    for (int missing_idx = 0; missing_idx < net.netSize(); missing_idx++) {
        const auto& records_missing_this = organized_data.records_by_missing[missing_idx];
        
        if (records_missing_this.empty()) continue;
        
        int n_values = structure.node_n_values[missing_idx];
        
        for (const auto& record : records_missing_this) {
            vector<double> posteriors = infer_missing_variable_cached(net, record,
                                                                     missing_idx, 
                                                                     structure,
                                                                     cpt_cache);
            
            for (int v = 0; v < n_values; v++) {
                if (posteriors[v] < 1e-10) continue;  
                
                double weight = posteriors[v];
                
                vector<int> complete_record = record;
                complete_record[missing_idx] = v;
                
                for (int i = 0; i < net.netSize(); i++) {
                    int value_idx = complete_record[i];
                    int cpt_base = get_cpt_index_fast(i, complete_record, structure);
                    expected_counts[i][cpt_base + value_idx] += weight;
                }
            }
        }
    }
}

void m_step_optimized(network& net, 
                      const vector<vector<double>>& expected_counts,
                      const NetworkStructure& structure) {
    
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
            
            int v = 0;
            for (; v + 3 < n_values; v += 4) {
                new_cpt[base_idx + v] = SMOOTHING + expected_counts[i][base_idx + v];
                new_cpt[base_idx + v + 1] = SMOOTHING + expected_counts[i][base_idx + v + 1];
                new_cpt[base_idx + v + 2] = SMOOTHING + expected_counts[i][base_idx + v + 2];
                new_cpt[base_idx + v + 3] = SMOOTHING + expected_counts[i][base_idx + v + 3];
                
                sum += new_cpt[base_idx + v] + new_cpt[base_idx + v + 1] + 
                       new_cpt[base_idx + v + 2] + new_cpt[base_idx + v + 3];
            }
            
            for (; v < n_values; v++) {
                new_cpt[base_idx + v] = SMOOTHING + expected_counts[i][base_idx + v];
                sum += new_cpt[base_idx + v];
            }
            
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

double compute_validation_log_likelihood(network& net,
                                         const DataByMissingPattern& val_data,
                                         const NetworkStructure& structure,
                                         const CPTCache& cpt_cache) {
    double total_log_likelihood = 0.0;
    const double MIN_PROB = 1e-10;
    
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
    
    for (int missing_idx = 0; missing_idx < net.netSize(); missing_idx++) {
        const auto& records_missing_this = val_data.records_by_missing[missing_idx];
        for (const auto& record : records_missing_this) {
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
        
        vector<vector<float>> old_cpts;
        for (int i = 0; i < net.netSize(); i++) {
            old_cpts.push_back(cpt_cache.get_cpt(i));
        }
        
        vector<vector<double>> expected_counts;
        e_step_ultra_optimized(net, train_organized, expected_counts, structure, cpt_cache);
        m_step_with_smoothing(net, expected_counts, structure, smoothing);
        
        if (iter >= 10) {
            double max_change = 0.0;
            for (int i = 0; i < net.netSize(); i++) {
                vector<float> new_cpt = net.get_nth_node(i)->get_CPT();
                for (size_t j = 0; j < new_cpt.size(); j++) {
                    max_change = max(max_change, (double)fabs(new_cpt[j] - old_cpts[i][j]));
                }
            }
            if (max_change < 1e-4) break;
        }
    }
}

double coarse_smoothing_search(network& net,
                              const vector<vector<int>>& data,
                              const NetworkStructure& structure,
                              unordered_map<string, int>& name_to_idx) {
    
    vector<double> test_smoothings;
    for (double s = 0.1; s <= 0.75; s += 0.05) {  
    test_smoothings.push_back(s);
    }

    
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
    
    for (double smoothing : test_smoothings) {

        quick_em_training(net, train_subset, structure, name_to_idx, smoothing);
        
        CPTCache cpt_cache;
        cpt_cache.cache_all(net);
        double holdout_ll = compute_validation_log_likelihood(net, holdout_organized, structure, cpt_cache);
        
        
        if (holdout_ll > best_holdout_ll) {
            best_holdout_ll = holdout_ll;
            best_smoothing = smoothing;
        }
    }
    
    return best_smoothing;
}

double fine_smoothing_search(network& net,
                            const vector<vector<int>>& data,
                            double initial_smoothing,
                            const NetworkStructure& structure,
                            unordered_map<string, int>& name_to_idx) {
    
    
    const double PHI = (1.0 + sqrt(5.0)) / 2.0;
    const double RESPHI = 2.0 - PHI;
    const double TOL = 0.01;
    
    double a = max(0.1, initial_smoothing - 0.15);
    double b = min(0.95, initial_smoothing + 0.15);
    
    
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
    
    auto eval_smoothing = [&](double smoothing) -> double {
        quick_em_training(net, train_subset, structure, name_to_idx, smoothing);
        CPTCache cpt_cache;
        cpt_cache.cache_all(net);
        return compute_validation_log_likelihood(net, holdout_organized, structure, cpt_cache);
    };
    
    double x1 = a + RESPHI * (b - a);
    double x2 = b - RESPHI * (b - a);
    
    double f1 = eval_smoothing(x1);
    
    double f2 = eval_smoothing(x2);
    
    int iteration = 2;
    while (fabs(b - a) > TOL && iteration <= 20) {
        if (f1 > f2) {  
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = a + RESPHI * (b - a);
            
            f1 = eval_smoothing(x1);
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = b - RESPHI * (b - a);
            
            f2 = eval_smoothing(x2);
        }
    }
    
    double best_smoothing = (f1 > f2) ? x1 : x2;
    
    return best_smoothing;
}
void run_final_em_training(network& net,
                          const vector<vector<int>>& data,
                          const NetworkStructure& structure,
                          unordered_map<string, int>& name_to_idx) {
    
    
    DataByMissingPattern organized_data;
    organized_data.organize_data(data, net.netSize());
    initialize_CPTs(net, data, name_to_idx, structure);
    
    CPTCache cpt_cache;
    const int MAX_ITERATIONS = 100;
    
    for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
        
        cpt_cache.cache_all(net);
        vector<vector<float>> old_cpts;
        for (int i = 0; i < net.netSize(); i++) {
            old_cpts.push_back(cpt_cache.get_cpt(i));
        }
        
        vector<vector<double>> expected_counts;
        e_step_ultra_optimized(net, organized_data, expected_counts, structure, cpt_cache);
        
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
        bool converged = false;
        if (iter >= MIN_ITERATIONS) {
            if (max_change < CONVERGENCE_THRESHOLD && avg_change < CONVERGENCE_THRESHOLD/10) {
                converged = true;
            } else if (change_ratio > 0.95 && change_ratio < 1.05 && avg_change < 1e-5) {
                converged = true;
            }
        }

        prev_avg_change = avg_change;

        if (converged) {
            break;
        }
    }
}

void learn_parameters(network& net, const string& datafile) {
    
    unordered_map<string, int> name_to_idx = create_name_to_index_map(net);
    NetworkStructure structure = precompute_network_structure(net, name_to_idx);
    vector<map<string, int>> value_to_int_maps = create_value_to_int_maps(net);
    vector<vector<int>> data = read_data(datafile, net, value_to_int_maps);
    
    double coarse_best = coarse_smoothing_search(net, data, structure, name_to_idx);
    
    double optimal_smoothing = fine_smoothing_search(net, data, coarse_best, structure, name_to_idx);
    
    SMOOTHING = optimal_smoothing;
    
    run_final_em_training(net, data, structure, name_to_idx);
    
}


int main(int argc, char* argv[]) {
    
    string bifFile = argv[1];
    string dataFile = argv[2];
    
    network BayesNet = read_network(bifFile.c_str());
    
    learn_parameters(BayesNet, dataFile);
    
    const string outputFile = "solved_hailfinder.bif";
    write_network(outputFile.c_str(), BayesNet);

    
    return 0;
}