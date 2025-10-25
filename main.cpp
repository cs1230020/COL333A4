#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <iomanip>

using namespace std;

// ============================================================================
// DATA STRUCTURES
// ============================================================================

struct Variable {
    string name;
    vector<string> values;
    vector<string> parents;
    map<string, vector<double>> cpt;
    map<string, vector<bool>> unknownFlags;
};

class BayesNet {
public:
    map<string, Variable> variables;
    vector<string> varOrder;
    
    void addVariable(const string& name, const vector<string>& vals) {
        Variable v;
        v.name = name;
        v.values = vals;
        variables[name] = v;
        varOrder.push_back(name);
    }
    
    void setParents(const string& name, const vector<string>& parents) {
        variables[name].parents = parents;
    }
};

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

string trim(const string& str) {
    size_t first = str.find_first_not_of(" \t\n\r");
    if (first == string::npos) return "";
    size_t last = str.find_last_not_of(" \t\n\r");
    return str.substr(first, last - first + 1);
}

vector<string> extractValues(const string& line) {
    vector<string> values;
    size_t start = line.find('{');
    size_t end = line.find('}');
    if (start != string::npos && end != string::npos) {
        string valueStr = line.substr(start + 1, end - start - 1);
        stringstream ss(valueStr);
        string value;
        while (ss >> value) {
            value.erase(remove(value.begin(), value.end(), '"'), value.end());
            if (!value.empty()) values.push_back(value);
        }
    }
    return values;
}

vector<string> extractParents(const string& line) {
    vector<string> parents;
    size_t start = line.find('(');
    size_t end = line.find(')');
    if (start != string::npos && end != string::npos) {
        string parentStr = line.substr(start + 1, end - start - 1);
        stringstream ss(parentStr);
        string parent;
        while (ss >> parent) {
            parent.erase(remove(parent.begin(), parent.end(), '"'), parent.end());
            parent.erase(remove(parent.begin(), parent.end(), ','), parent.end());
            if (!parent.empty()) parents.push_back(parent);
        }
        if (!parents.empty()) parents.erase(parents.begin());
    }
    return parents;
}

void generateParentConfigs(const vector<string>& parents, const BayesNet& net, 
                          vector<string>& configs, string current = "", int depth = 0) {
    if (depth == parents.size()) {
        configs.push_back(current.empty() ? "" : current.substr(0, current.size() - 1));
        return;
    }
    
    const Variable& parent = net.variables.at(parents[depth]);
    for (const string& val : parent.values) {
        generateParentConfigs(parents, net, configs, current + val + ",", depth + 1);
    }
}

// ============================================================================
// BIF PARSER
// ============================================================================

BayesNet parseBIF(const string& filename) {
    BayesNet net;
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot open " << filename << endl;
        exit(1);
    }
    
    string line;
    string currentVar;
    
    while (getline(file, line)) {
        line = trim(line);
        if (line.empty() || (line.size() > 1 && line[0] == '/' && line[1] == '/')) continue;
        
        if (line.find("variable") != string::npos && line.find("\"") != string::npos) {
            size_t start = line.find('"') + 1;
            size_t end = line.find('"', start);
            currentVar = line.substr(start, end - start);
            
            while (getline(file, line)) {
                line = trim(line);
                if (line.find("type discrete") != string::npos) {
                    vector<string> values = extractValues(line);
                    net.addVariable(currentVar, values);
                    break;
                }
                if (line.find("}") != string::npos) break;
            }
        }
        
        if (line.find("probability") != string::npos && line.find("\"") != string::npos) {
            size_t start = line.find('"') + 1;
            size_t end = line.find('"', start);
            currentVar = line.substr(start, end - start);
            
            vector<string> parents = extractParents(line);
            net.setParents(currentVar, parents);
            
            while (getline(file, line)) {
                line = trim(line);
                if (line.find("table") != string::npos) {
                    size_t tablePos = line.find("table");
                    size_t startProb = tablePos + 5;
                    size_t endProb = line.find(';', startProb);
                    
                    string probStr = line.substr(startProb, endProb - startProb);
                    stringstream ss(probStr);
                    vector<double> probs;
                    double prob;
                    while (ss >> prob) {
                        probs.push_back(prob);
                    }
                    
                    Variable& var = net.variables[currentVar];
                    if (parents.empty()) {
                        var.cpt[""] = probs;
                        vector<bool> flags(probs.size());
                        for (size_t i = 0; i < probs.size(); i++) {
                            flags[i] = (probs[i] < 0);
                        }
                        var.unknownFlags[""] = flags;
                    } else {
                        vector<string> configs;
                        generateParentConfigs(parents, net, configs);
                        
                        int numValues = var.values.size();
                        int probIdx = 0;
                        for (const string& config : configs) {
                            vector<double> configProbs;
                            vector<bool> flags;
                            for (int i = 0; i < numValues; i++) {
                                if (probIdx < probs.size()) {
                                    configProbs.push_back(probs[probIdx]);
                                    flags.push_back(probs[probIdx] < 0);
                                    probIdx++;
                                }
                            }
                            var.cpt[config] = configProbs;
                            var.unknownFlags[config] = flags;
                        }
                    }
                    break;
                }
                if (line.find("}") != string::npos) break;
            }
        }
    }
    
    file.close();
    return net;
}

// ============================================================================
// DATA PARSER
// ============================================================================

vector<map<string, string>> parseData(const string& filename, const BayesNet& net) {
    vector<map<string, string>> dataset;
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot open " << filename << endl;
        exit(1);
    }
    
    string line;
    while (getline(file, line)) {
        line = trim(line);
        if (line.empty()) continue;
        
        map<string, string> record;
        stringstream ss(line);
        string value;
        int idx = 0;
        
        while (ss >> value) {
            value.erase(remove(value.begin(), value.end(), '"'), value.end());
            value.erase(remove(value.begin(), value.end(), ','), value.end());
            
            if (idx < net.varOrder.size()) {
                record[net.varOrder[idx]] = value;
            }
            idx++;
        }
        
        dataset.push_back(record);
    }
    
    file.close();
    return dataset;
}

// ============================================================================
// PARAMETER LEARNING
// ============================================================================

void learnParameters(BayesNet& net, const vector<map<string, string>>& dataset) {
    map<string, map<string, vector<double>>> counts;
    map<string, map<string, double>> totals;
    
    for (auto& varPair : net.variables) {
        const string& varName = varPair.first;
        Variable& var = varPair.second;
        
        for (auto& cptEntry : var.cpt) {
            const string& config = cptEntry.first;
            counts[varName][config] = vector<double>(var.values.size(), 0.0);
            totals[varName][config] = 0.0;
        }
    }
    
    int maxIterations = 50;
    double convergenceThreshold = 1e-6;
    
    for (int iter = 0; iter < maxIterations; iter++) {
        for (auto& varPair : net.variables) {
            const string& varName = varPair.first;
            Variable& var = varPair.second;
            for (auto& cptEntry : var.cpt) {
                const string& config = cptEntry.first;
                fill(counts[varName][config].begin(), counts[varName][config].end(), 0.0);
                totals[varName][config] = 0.0;
            }
        }
        
        for (const auto& record : dataset) {
            string missingVar = "";
            for (const auto& varName : net.varOrder) {
                if (record.at(varName) == "?") {
                    missingVar = varName;
                    break;
                }
            }
            
            if (missingVar.empty()) {
                for (const auto& varName : net.varOrder) {
                    const Variable& var = net.variables.at(varName);
                    string value = record.at(varName);
                    
                    string config = "";
                    if (!var.parents.empty()) {
                        for (const string& parent : var.parents) {
                            config += record.at(parent) + ",";
                        }
                        config = config.substr(0, config.size() - 1);
                    }
                    
                    int valIdx = -1;
                    for (size_t i = 0; i < var.values.size(); i++) {
                        if (var.values[i] == value) {
                            valIdx = i;
                            break;
                        }
                    }
                    
                    if (valIdx >= 0) {
                        counts[varName][config][valIdx] += 1.0;
                        totals[varName][config] += 1.0;
                    }
                }
            } else {
                const Variable& missingVariable = net.variables.at(missingVar);
                vector<double> valueProbs(missingVariable.values.size(), 1.0);
                
                string missingConfig = "";
                if (!missingVariable.parents.empty()) {
                    for (const string& parent : missingVariable.parents) {
                        missingConfig += record.at(parent) + ",";
                    }
                    missingConfig = missingConfig.substr(0, missingConfig.size() - 1);
                }
                
                if (missingVariable.cpt.find(missingConfig) != missingVariable.cpt.end()) {
                    const vector<double>& probs = missingVariable.cpt.at(missingConfig);
                    for (size_t i = 0; i < probs.size() && i < valueProbs.size(); i++) {
                        valueProbs[i] = max(probs[i], 0.01);
                    }
                }
                
                for (size_t valIdx = 0; valIdx < missingVariable.values.size(); valIdx++) {
                    map<string, string> completeRecord = record;
                    completeRecord[missingVar] = missingVariable.values[valIdx];
                    
                    double likelihood = 1.0;
                    for (const auto& varName : net.varOrder) {
                        const Variable& var = net.variables.at(varName);
                        bool isParent = find(var.parents.begin(), var.parents.end(), missingVar) != var.parents.end();
                        
                        if (isParent) {
                            string config = "";
                            if (!var.parents.empty()) {
                                for (const string& parent : var.parents) {
                                    config += completeRecord.at(parent) + ",";
                                }
                                config = config.substr(0, config.size() - 1);
                            }
                            
                            string obsValue = record.at(varName);
                            int obsValIdx = -1;
                            for (size_t i = 0; i < var.values.size(); i++) {
                                if (var.values[i] == obsValue) {
                                    obsValIdx = i;
                                    break;
                                }
                            }
                            
                            if (obsValIdx >= 0 && var.cpt.find(config) != var.cpt.end()) {
                                double prob = var.cpt.at(config)[obsValIdx];
                                likelihood *= max(prob, 0.01);
                            }
                        }
                    }
                    
                    valueProbs[valIdx] *= likelihood;
                }
                
                double sum = 0.0;
                for (double p : valueProbs) sum += p;
                if (sum > 0) {
                    for (double& p : valueProbs) p /= sum;
                }
                
                for (size_t valIdx = 0; valIdx < missingVariable.values.size(); valIdx++) {
                    double weight = valueProbs[valIdx];
                    map<string, string> completeRecord = record;
                    completeRecord[missingVar] = missingVariable.values[valIdx];
                    
                    for (const auto& varName : net.varOrder) {
                        const Variable& var = net.variables.at(varName);
                        string value = completeRecord.at(varName);
                        
                        string config = "";
                        if (!var.parents.empty()) {
                            for (const string& parent : var.parents) {
                                config += completeRecord.at(parent) + ",";
                            }
                            config = config.substr(0, config.size() - 1);
                        }
                        
                        int valueIdx = -1;
                        for (size_t i = 0; i < var.values.size(); i++) {
                            if (var.values[i] == value) {
                                valueIdx = i;
                                break;
                            }
                        }
                        
                        if (valueIdx >= 0) {
                            counts[varName][config][valueIdx] += weight;
                            totals[varName][config] += weight;
                        }
                    }
                }
            }
        }
        
        bool converged = true;
        for (auto& varPair : net.variables) {
            const string& varName = varPair.first;
            Variable& var = varPair.second;
            
            for (auto& cptEntry : var.cpt) {
                const string& config = cptEntry.first;
                vector<double>& probs = cptEntry.second;
                
                for (size_t i = 0; i < probs.size(); i++) {
                    if (var.unknownFlags[config][i]) {
                        double oldProb = probs[i];
                        double total = totals[varName][config];
                        
                        if (total > 0) {
                            probs[i] = counts[varName][config][i] / total;
                        } else {
                            probs[i] = 1.0 / var.values.size();
                        }
                        
                        if (fabs(probs[i] - oldProb) > convergenceThreshold) {
                            converged = false;
                        }
                    }
                }
            }
        }
        
        if (converged && iter > 5) break;
    }
    
    double smoothing = 0.001;
    for (auto& varPair : net.variables) {
        Variable& var = varPair.second;
        for (auto& cptEntry : var.cpt) {
            vector<double>& probs = cptEntry.second;
            double sum = 0.0;
            for (size_t i = 0; i < probs.size(); i++) {
                probs[i] += smoothing;
                sum += probs[i];
            }
            for (size_t i = 0; i < probs.size(); i++) {
                probs[i] /= sum;
            }
        }
    }
}

// ============================================================================
// BIF WRITER
// ============================================================================

void writeBIF(const string& filename, const BayesNet& net) {
    ofstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot write to " << filename << endl;
        exit(1);
    }
    
    file << fixed << setprecision(4);
    
    for (const string& varName : net.varOrder) {
        const Variable& var = net.variables.at(varName);
        file << "variable \"" << var.name << "\" {\n";
        file << "  type discrete[" << var.values.size() << "] {";
        for (size_t i = 0; i < var.values.size(); i++) {
            file << " \"" << var.values[i] << "\"";
        }
        file << " };\n";
        file << "}\n";
    }
    
    for (const string& varName : net.varOrder) {
        const Variable& var = net.variables.at(varName);
        
        file << "probability(\"" << var.name << "\"";
        if (!var.parents.empty()) {
            for (const string& parent : var.parents) {
                file << " \"" << parent << "\"";
            }
        }
        file << ") {\n";
        file << "  table";
        
        if (var.parents.empty()) {
            for (double prob : var.cpt.at("")) {
                file << " " << prob;
            }
        } else {
            vector<string> configs;
            generateParentConfigs(var.parents, net, configs);
            for (const string& config : configs) {
                for (double prob : var.cpt.at(config)) {
                    file << " " << prob;
                }
            }
        }
        
        file << " ;\n";
        file << "}\n";
    }
    
    file.close();
}

// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char* argv[]) {
    if (argc != 3) {
        cerr << "Usage: ./learn <network.bif> <data.dat>" << endl;
        return 1;
    }
    
    string bifFile = argv[1];
    string dataFile = argv[2];
    
    cout << "Parsing BIF file: " << bifFile << endl;
    BayesNet net = parseBIF(bifFile);
    cout << "Variables loaded: " << net.variables.size() << endl;
    
    cout << "Parsing data file: " << dataFile << endl;
    vector<map<string, string>> dataset = parseData(dataFile, net);
    cout << "Records loaded: " << dataset.size() << endl;
    
    cout << "Learning parameters..." << endl;
    learnParameters(net, dataset);
    cout << "Learning complete!" << endl;
    
    cout << "Writing output to solved_hailfinder.bif" << endl;
    writeBIF("solved_hailfinder.bif", net);
    cout << "Done!" << endl;
    
    return 0;
}