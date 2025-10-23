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

// Structure to represent a variable in Bayesian Network
struct Variable {
    string name;
    vector<string> values;
    vector<string> parents;
    map<string, vector<double>> cpt; // parent_config -> probabilities
};

// Bayesian Network class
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

// Helper functions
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
        if (!parents.empty()) parents.erase(parents.begin()); // Remove variable itself
    }
    return parents;
}

//
