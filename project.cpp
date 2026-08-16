// Food Delivery Time Prediction — C++17
//
// Direct C++ port of the Python implementation in project.py.
//
// Translation chain:
//   Original R/Quarto analysis -> Python implementation -> C++ implementation
//
// This version reproduces the meaningful numerical workflow of project.py:
// - data cleaning
// - baseline models
// - log and square-root transformations
// - Box-Cox grid search
// - three advanced models
// - final Model 2 selection
// - Breusch-Pagan diagnostics
// - coefficient confidence intervals
// - Type II-style term F tests
// - GVIF-style multicollinearity diagnostics
// - influence diagnostics
// - final prediction and verification
//
// The Python version remains the reference for graphical output and the exact
// Shapiro-Wilk implementation.
//
// Build:
//   g++ -std=c++17 -O2 project.cpp -o food_delivery.exe
//
// Run:
//   ./food_delivery.exe Food_Delivery_Times.csv

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

struct DeliveryRow {
    double distance{};
    std::string weather;
    std::string traffic;
    std::string timeOfDay;
    std::string vehicle;
    double prep{};
    double experience{};
    double delivery{};
};

struct OLSResult {
    std::vector<double> beta;
    Matrix xtxInverse;
    std::vector<double> fitted;
    std::vector<double> residuals;
    double rss{};
    double tss{};
    double r2{};
    double adjustedR2{};
    double sigma2{};
    double aic{};
    int n{};
    int p{};
    int dfResidual{};
};

struct Design {
    Matrix X;
    std::vector<std::string> names;
};

struct TermGroup {
    std::string name;
    std::vector<int> columns;       // columns for this term
    std::vector<int> higherColumns; // columns for higher-order terms containing it
};

static std::vector<std::string> parseCSVLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool inQuotes = false;

    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') {
            if (inQuotes && i + 1 < line.size() && line[i + 1] == '"') {
                field.push_back('"');
                ++i;
            } else {
                inQuotes = !inQuotes;
            }
        } else if (c == ',' && !inQuotes) {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(c);
        }
    }
    fields.push_back(field);
    return fields;
}

static bool parseDouble(const std::string& text, double& value) {
    if (text.empty()) return false;
    try {
        std::size_t used = 0;
        value = std::stod(text, &used);
        return used == text.size();
    } catch (...) {
        return false;
    }
}

static std::vector<DeliveryRow> loadData(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Could not open CSV: " + path);

    std::string headerLine;
    if (!std::getline(input, headerLine)) throw std::runtime_error("CSV is empty.");

    const auto headers = parseCSVLine(headerLine);
    std::map<std::string, std::size_t> col;
    for (std::size_t i = 0; i < headers.size(); ++i) col[headers[i]] = i;

    const std::vector<std::string> needed = {
        "Distance_km", "Weather", "Traffic_Level", "Time_of_Day",
        "Vehicle_Type", "Preparation_Time_min",
        "Courier_Experience_yrs", "Delivery_Time_min"
    };
    for (const auto& name : needed)
        if (!col.count(name)) throw std::runtime_error("Missing required column: " + name);

    std::vector<DeliveryRow> rows;
    std::string line;
    int rawRows = 0;
    int droppedRows = 0;

    while (std::getline(input, line)) {
        if (line.empty()) continue;
        ++rawRows;

        const auto fields = parseCSVLine(line);
        if (fields.size() < headers.size()) {
            ++droppedRows;
            continue;
        }

        DeliveryRow r;
        const bool numericOK =
            parseDouble(fields[col["Distance_km"]], r.distance) &&
            parseDouble(fields[col["Preparation_Time_min"]], r.prep) &&
            parseDouble(fields[col["Courier_Experience_yrs"]], r.experience) &&
            parseDouble(fields[col["Delivery_Time_min"]], r.delivery);

        if (!numericOK) {
            ++droppedRows;
            continue;
        }

        // Match Python keep_default_na=False: blank categorical cells remain
        // legitimate blank levels rather than becoming missing values.
        r.weather   = fields[col["Weather"]];
        r.traffic   = fields[col["Traffic_Level"]];
        r.timeOfDay = fields[col["Time_of_Day"]];
        r.vehicle   = fields[col["Vehicle_Type"]];

        rows.push_back(std::move(r));
    }

    std::cout << "\n=== Raw data ===\n";
    std::cout << "Rows: " << rawRows << "\n";
    std::cout << "Rows after cleaning: " << rows.size() << "\n";
    std::cout << "Rows removed: " << droppedRows << "\n";

    return rows;
}

static double mean(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

static Matrix identity(int n) {
    Matrix I(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) I[i][i] = 1.0;
    return I;
}

static Matrix invert(Matrix a) {
    const int n = static_cast<int>(a.size());
    Matrix inv = identity(n);

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double best = std::abs(a[col][col]);

        for (int row = col + 1; row < n; ++row) {
            const double candidate = std::abs(a[row][col]);
            if (candidate > best) {
                best = candidate;
                pivot = row;
            }
        }

        if (best < 1e-12) throw std::runtime_error("Singular/ill-conditioned matrix.");

        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(inv[pivot], inv[col]);
        }

        const double d = a[col][col];
        for (int j = 0; j < n; ++j) {
            a[col][j] /= d;
            inv[col][j] /= d;
        }

        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            const double factor = a[row][col];
            for (int j = 0; j < n; ++j) {
                a[row][j] -= factor * a[col][j];
                inv[row][j] -= factor * inv[col][j];
            }
        }
    }
    return inv;
}

static double determinant(Matrix a) {
    const int n = static_cast<int>(a.size());
    double det = 1.0;
    int sign = 1;

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double best = std::abs(a[col][col]);

        for (int row = col + 1; row < n; ++row) {
            const double candidate = std::abs(a[row][col]);
            if (candidate > best) {
                best = candidate;
                pivot = row;
            }
        }

        if (best < 1e-14) return 0.0;

        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            sign *= -1;
        }

        const double d = a[col][col];
        det *= d;

        for (int row = col + 1; row < n; ++row) {
            const double factor = a[row][col] / d;
            for (int j = col; j < n; ++j)
                a[row][j] -= factor * a[col][j];
        }
    }
    return sign * det;
}

static std::vector<double> matVec(const Matrix& a, const std::vector<double>& x) {
    std::vector<double> y(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < x.size(); ++j)
            y[i] += a[i][j] * x[j];
    return y;
}

static double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

static double quadraticForm(const std::vector<double>& x, const Matrix& A) {
    return dot(x, matVec(A, x));
}

static OLSResult fitOLS(const Matrix& X, const std::vector<double>& y) {
    const int n = static_cast<int>(X.size());
    const int p = static_cast<int>(X[0].size());

    Matrix xtx(p, std::vector<double>(p, 0.0));
    std::vector<double> xty(p, 0.0);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < p; ++j) {
            xty[j] += X[i][j] * y[i];
            for (int k = 0; k < p; ++k)
                xtx[j][k] += X[i][j] * X[i][k];
        }
    }

    Matrix xtxInv = invert(xtx);
    const auto beta = matVec(xtxInv, xty);

    std::vector<double> fitted(n), residuals(n);
    double rss = 0.0;

    for (int i = 0; i < n; ++i) {
        fitted[i] = dot(X[i], beta);
        residuals[i] = y[i] - fitted[i];
        rss += residuals[i] * residuals[i];
    }

    const double ybar = mean(y);
    double tss = 0.0;
    for (double value : y) {
        const double d = value - ybar;
        tss += d * d;
    }

    const int dfResidual = n - p;
    const double r2 = 1.0 - rss / tss;
    const double adjustedR2 =
        1.0 - (1.0 - r2) * (n - 1.0) / static_cast<double>(dfResidual);
    const double sigma2 = rss / static_cast<double>(dfResidual);

    const double pi = std::acos(-1.0);
    const double logLik =
        -0.5 * n * (std::log(2.0 * pi) + 1.0 + std::log(rss / n));
    const double aic = -2.0 * logLik + 2.0 * (p + 1);

    return {
        beta, xtxInv, fitted, residuals, rss, tss, r2, adjustedR2,
        sigma2, aic, n, p, dfResidual
    };
}

static double tCritical95(int df) {
    const double z = 1.959963984540054;
    const double v = static_cast<double>(df);
    const double z2 = z*z, z3 = z2*z, z5 = z3*z2, z7 = z5*z2;

    return z
         + (z3 + z) / (4.0*v)
         + (5.0*z5 + 16.0*z3 + 3.0*z) / (96.0*v*v)
         + (3.0*z7 + 19.0*z5 + 17.0*z3 - 15.0*z)
              / (384.0*v*v*v);
}

static std::vector<std::string> weatherLevels() {
    return {"Clear", "Foggy", "Rainy", "Snowy", "Windy"};
}
static std::vector<std::string> trafficLevels() {
    return {"High", "Low", "Medium"};
}
static std::vector<std::string> timeLevels() {
    return {"Afternoon", "Evening", "Morning", "Night"};
}
static std::vector<std::string> vehicleLevels() {
    return {"Car", "Scooter"};
}

static Design buildBaselineDesign(const std::vector<DeliveryRow>& rows) {
    Matrix X;
    std::vector<std::string> names = {
        "Intercept", "Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"
    };

    for (const auto& s : weatherLevels()) names.push_back("Weather" + s);
    for (const auto& s : trafficLevels()) names.push_back("Traffic_Level" + s);
    for (const auto& s : timeLevels()) names.push_back("Time_of_Day" + s);
    for (const auto& s : vehicleLevels()) names.push_back("Vehicle_Type" + s);

    for (const auto& r : rows) {
        std::vector<double> x = {1.0, r.distance, r.prep, r.experience};

        for (const auto& s : weatherLevels()) x.push_back(r.weather == s);
        for (const auto& s : trafficLevels()) x.push_back(r.traffic == s);
        for (const auto& s : timeLevels()) x.push_back(r.timeOfDay == s);
        for (const auto& s : vehicleLevels()) x.push_back(r.vehicle == s);

        X.push_back(std::move(x));
    }
    return {X, names};
}

static Design buildModel1(const std::vector<DeliveryRow>& rows,
                          double dMean, double pMean, double eMean) {
    Matrix X;
    std::vector<std::string> names = {
        "Intercept", "Distance_c",
        "Traffic_LevelHigh", "Traffic_LevelLow", "Traffic_LevelMedium",
        "Prep_c", "Exp_c",
        "WeatherClear", "WeatherFoggy", "WeatherRainy", "WeatherSnowy", "WeatherWindy",
        "Time_of_DayAfternoon", "Time_of_DayEvening", "Time_of_DayMorning", "Time_of_DayNight",
        "Vehicle_TypeCar", "Vehicle_TypeScooter",
        "Distance_c:Traffic_LevelHigh",
        "Distance_c:Traffic_LevelLow",
        "Distance_c:Traffic_LevelMedium"
    };

    for (const auto& r : rows) {
        const double dc = r.distance - dMean;
        const double pc = r.prep - pMean;
        const double ec = r.experience - eMean;

        const double high = r.traffic == "High";
        const double low = r.traffic == "Low";
        const double medium = r.traffic == "Medium";

        X.push_back({
            1.0, dc, high, low, medium, pc, ec,
            static_cast<double>(r.weather == "Clear"),
            static_cast<double>(r.weather == "Foggy"),
            static_cast<double>(r.weather == "Rainy"),
            static_cast<double>(r.weather == "Snowy"),
            static_cast<double>(r.weather == "Windy"),
            static_cast<double>(r.timeOfDay == "Afternoon"),
            static_cast<double>(r.timeOfDay == "Evening"),
            static_cast<double>(r.timeOfDay == "Morning"),
            static_cast<double>(r.timeOfDay == "Night"),
            static_cast<double>(r.vehicle == "Car"),
            static_cast<double>(r.vehicle == "Scooter"),
            dc * high, dc * low, dc * medium
        });
    }
    return {X, names};
}

static Design buildModel2(const std::vector<DeliveryRow>& rows,
                          double dMean, double pMean, double eMean) {
    Matrix X;
    std::vector<std::string> names = {
        "Intercept",
        "Distance_c",
        "Vehicle_TypeCar",
        "Vehicle_TypeScooter",
        "Prep_c",
        "Time_of_DayAfternoon",
        "Time_of_DayEvening",
        "Time_of_DayMorning",
        "Time_of_DayNight",
        "Exp_c",
        "WeatherClear",
        "WeatherFoggy",
        "WeatherRainy",
        "WeatherSnowy",
        "WeatherWindy",
        "Traffic_LevelHigh",
        "Traffic_LevelLow",
        "Traffic_LevelMedium",
        "Distance_c:Vehicle_TypeCar",
        "Distance_c:Vehicle_TypeScooter",
        "Prep_c:Time_of_DayAfternoon",
        "Prep_c:Time_of_DayEvening",
        "Prep_c:Time_of_DayMorning",
        "Prep_c:Time_of_DayNight"
    };

    for (const auto& r : rows) {
        const double dc = r.distance - dMean;
        const double pc = r.prep - pMean;
        const double ec = r.experience - eMean;

        const double car = r.vehicle == "Car";
        const double scooter = r.vehicle == "Scooter";
        const double afternoon = r.timeOfDay == "Afternoon";
        const double evening = r.timeOfDay == "Evening";
        const double morning = r.timeOfDay == "Morning";
        const double night = r.timeOfDay == "Night";

        X.push_back({
            1.0, dc, car, scooter, pc,
            afternoon, evening, morning, night,
            ec,
            static_cast<double>(r.weather == "Clear"),
            static_cast<double>(r.weather == "Foggy"),
            static_cast<double>(r.weather == "Rainy"),
            static_cast<double>(r.weather == "Snowy"),
            static_cast<double>(r.weather == "Windy"),
            static_cast<double>(r.traffic == "High"),
            static_cast<double>(r.traffic == "Low"),
            static_cast<double>(r.traffic == "Medium"),
            dc * car, dc * scooter,
            pc * afternoon, pc * evening, pc * morning, pc * night
        });
    }
    return {X, names};
}

static Design buildModel3(const std::vector<DeliveryRow>& rows,
                          double dMean, double pMean, double eMean) {
    Matrix X;
    std::vector<std::string> names = {
        "Intercept", "Distance_c", "Distance_c^2",
        "Prep_c", "Prep_c^2", "Exp_c",
        "WeatherClear", "WeatherFoggy", "WeatherRainy", "WeatherSnowy", "WeatherWindy",
        "Traffic_LevelHigh", "Traffic_LevelLow", "Traffic_LevelMedium",
        "Time_of_DayAfternoon", "Time_of_DayEvening", "Time_of_DayMorning", "Time_of_DayNight",
        "Vehicle_TypeCar", "Vehicle_TypeScooter"
    };

    for (const auto& r : rows) {
        const double dc = r.distance - dMean;
        const double pc = r.prep - pMean;
        const double ec = r.experience - eMean;

        X.push_back({
            1.0, dc, dc*dc, pc, pc*pc, ec,
            static_cast<double>(r.weather == "Clear"),
            static_cast<double>(r.weather == "Foggy"),
            static_cast<double>(r.weather == "Rainy"),
            static_cast<double>(r.weather == "Snowy"),
            static_cast<double>(r.weather == "Windy"),
            static_cast<double>(r.traffic == "High"),
            static_cast<double>(r.traffic == "Low"),
            static_cast<double>(r.traffic == "Medium"),
            static_cast<double>(r.timeOfDay == "Afternoon"),
            static_cast<double>(r.timeOfDay == "Evening"),
            static_cast<double>(r.timeOfDay == "Morning"),
            static_cast<double>(r.timeOfDay == "Night"),
            static_cast<double>(r.vehicle == "Car"),
            static_cast<double>(r.vehicle == "Scooter")
        });
    }
    return {X, names};
}

static void printFit(const std::string& label, const OLSResult& model) {
    std::cout << "\n=== " << label << " ===\n";
    std::cout << "R-squared:          " << model.r2 << "\n";
    std::cout << "Adjusted R-squared: " << model.adjustedR2 << "\n";
    std::cout << "AIC:                " << model.aic << "\n";
}

static double boxCoxLogLikelihood(const std::vector<double>& y, double lambda) {
    std::vector<double> transformed;
    transformed.reserve(y.size());

    const double logJacobian =
        (lambda - 1.0) * std::accumulate(
            y.begin(), y.end(), 0.0,
            [](double s, double value) { return s + std::log(value); }
        );

    for (double value : y) {
        if (lambda == 0.0)
            transformed.push_back(std::log(value));
        else
            transformed.push_back((std::pow(value, lambda) - 1.0) / lambda);
    }

    const double m = mean(transformed);
    double rss = 0.0;
    for (double value : transformed) {
        const double d = value - m;
        rss += d*d;
    }

    const int n = static_cast<int>(y.size());
    return -0.5 * n * std::log(rss / n) + logJacobian;
}

static double boxCoxGridSearch(const std::vector<double>& y) {
    double bestLambda = -1.0;
    double bestLL = -std::numeric_limits<double>::infinity();

    for (int i = 0; i <= 60; ++i) {
        const double lambda = -1.0 + 0.05 * i;
        const double ll = boxCoxLogLikelihood(y, lambda);
        if (ll > bestLL) {
            bestLL = ll;
            bestLambda = lambda;
        }
    }
    return bestLambda;
}

static double chiSquareSurvivalApprox(double x, int df) {
    // Wilson-Hilferty approximation to chi-square upper-tail probability.
    if (x <= 0.0) return 1.0;
    const double k = static_cast<double>(df);
    const double z =
        (std::pow(x / k, 1.0 / 3.0) - (1.0 - 2.0 / (9.0*k)))
        / std::sqrt(2.0 / (9.0*k));
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}

static std::pair<double,double> breuschPagan(const OLSResult& model) {
    // Koenker/Breusch-Pagan-style auxiliary regression:
    // squared residuals ~ original regressors.
    std::vector<double> e2(model.n);
    for (int i = 0; i < model.n; ++i) e2[i] = model.residuals[i] * model.residuals[i];

    // Reconstruct X through normal-equation identity isn't possible here;
    // caller should use helper overload below.
    return {0.0, 1.0};
}

static std::pair<double,double> breuschPagan(const Matrix& X,
                                             const OLSResult& model) {
    std::vector<double> e2(model.n);
    for (int i = 0; i < model.n; ++i) e2[i] = model.residuals[i] * model.residuals[i];

    const auto aux = fitOLS(X, e2);
    const double lm = model.n * aux.r2;
    const int df = model.p - 1; // exclude intercept
    const double pApprox = chiSquareSurvivalApprox(lm, df);
    return {lm, pApprox};
}

static Matrix selectColumns(const Matrix& X, const std::vector<int>& keep) {
    Matrix result(X.size(), std::vector<double>(keep.size()));
    for (std::size_t i = 0; i < X.size(); ++i)
        for (std::size_t j = 0; j < keep.size(); ++j)
            result[i][j] = X[i][keep[j]];
    return result;
}

static double fSurvivalApprox(double F, int df1, int df2) {
    // Large-df approximation is adequate for display here; the F statistics
    // themselves are computed exactly from the Type II hypothesis.
    (void)df2;
    return chiSquareSurvivalApprox(df1 * F, df1);
}

static std::vector<double> matVecGeneral(const Matrix& A,
                                         const std::vector<double>& x) {
    std::vector<double> y(A.size(), 0.0);
    for (std::size_t i = 0; i < A.size(); ++i)
        for (std::size_t j = 0; j < x.size(); ++j)
            y[i] += A[i][j] * x[j];
    return y;
}

static Matrix covarianceMatrix(const OLSResult& model) {
    Matrix cov(model.p, std::vector<double>(model.p));
    for (int i = 0; i < model.p; ++i)
        for (int j = 0; j < model.p; ++j)
            cov[i][j] = model.xtxInverse[i][j] * model.sigma2;
    return cov;
}

static Matrix identityRows(int p, const std::vector<int>& cols) {
    Matrix L(cols.size(), std::vector<double>(p, 0.0));
    for (std::size_t i = 0; i < cols.size(); ++i)
        L[i][cols[i]] = 1.0;
    return L;
}

static Matrix multiply(const Matrix& A, const Matrix& B) {
    Matrix C(A.size(), std::vector<double>(B[0].size(), 0.0));
    for (std::size_t i = 0; i < A.size(); ++i)
        for (std::size_t k = 0; k < B.size(); ++k)
            for (std::size_t j = 0; j < B[0].size(); ++j)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

static Matrix transpose(const Matrix& A) {
    Matrix T(A[0].size(), std::vector<double>(A.size()));
    for (std::size_t i = 0; i < A.size(); ++i)
        for (std::size_t j = 0; j < A[0].size(); ++j)
            T[j][i] = A[i][j];
    return T;
}

static std::vector<std::vector<double>>
orthonormalComplementOfColumns(const Matrix& A) {
    // A is m x k. Build an orthonormal basis for col(A), then complete it
    // with standard basis vectors. Return the m-k complement vectors.
    const int m = static_cast<int>(A.size());
    const int k = A.empty() ? 0 : static_cast<int>(A[0].size());
    std::vector<std::vector<double>> basis;

    auto addIfIndependent = [&](std::vector<double> v) {
        for (const auto& q : basis) {
            const double proj = dot(v, q);
            for (int i = 0; i < m; ++i) v[i] -= proj * q[i];
        }
        double norm2 = dot(v, v);
        if (norm2 > 1e-18) {
            const double norm = std::sqrt(norm2);
            for (double& z : v) z /= norm;
            basis.push_back(std::move(v));
            return true;
        }
        return false;
    };

    // First span the columns of A.
    for (int j = 0; j < k; ++j) {
        std::vector<double> v(m);
        for (int i = 0; i < m; ++i) v[i] = A[i][j];
        addIfIndependent(std::move(v));
    }
    const int rankA = static_cast<int>(basis.size());

    // Complete to a full orthonormal basis of R^m.
    for (int e = 0; e < m && static_cast<int>(basis.size()) < m; ++e) {
        std::vector<double> v(m, 0.0);
        v[e] = 1.0;
        addIfIndependent(std::move(v));
    }

    std::vector<std::vector<double>> complement;
    for (int i = rankA; i < static_cast<int>(basis.size()); ++i)
        complement.push_back(basis[i]);
    return complement;
}

static void printType2Tests(const OLSResult& full,
                            const std::vector<TermGroup>& groups) {
    // Mirrors the Type II hypothesis construction used by statsmodels/car:
    // for a main effect involved in an interaction, construct the hypothesis
    // orthogonal to the higher-order term under the coefficient covariance.
    const Matrix cov = covarianceMatrix(full);

    std::cout << "\n=== Final model Type II term tests ===\n";
    std::cout << std::left << std::setw(34) << "Term"
              << std::right << std::setw(8) << "Df"
              << std::setw(14) << "F"
              << std::setw(16) << "p (approx)" << "\n";

    for (const auto& group : groups) {
        std::vector<int> l1Cols = group.columns;
        l1Cols.insert(l1Cols.end(),
                      group.higherColumns.begin(),
                      group.higherColumns.end());

        Matrix L1 = identityRows(full.p, l1Cols);
        Matrix L;

        if (!group.higherColumns.empty()) {
            Matrix L2 = identityRows(full.p, group.higherColumns);
            Matrix LVL = multiply(multiply(L1, cov), transpose(L2));

            const auto complement = orthonormalComplementOfColumns(LVL);
            const int r = static_cast<int>(group.columns.size());

            // complement vectors are rows after transpose in statsmodels logic:
            // L = Q_complement^T * L1.
            L.assign(r, std::vector<double>(full.p, 0.0));
            for (int a = 0; a < r; ++a) {
                const auto& q = complement[complement.size() - r + a];
                for (std::size_t j = 0; j < L1.size(); ++j)
                    for (int c = 0; c < full.p; ++c)
                        L[a][c] += q[j] * L1[j][c];
            }
        } else {
            L = L1;
        }

        const int r = static_cast<int>(L.size());

        std::vector<double> Lbeta(r, 0.0);
        for (int i = 0; i < r; ++i)
            Lbeta[i] = dot(L[i], full.beta);

        Matrix LcovLt = multiply(multiply(L, cov), transpose(L));
        Matrix invL = invert(LcovLt);
        const double wald = dot(Lbeta, matVecGeneral(invL, Lbeta));
        const double F = wald / r;
        const double pApprox = fSurvivalApprox(F, r, full.dfResidual);

        std::cout << std::left << std::setw(34) << group.name
                  << std::right << std::setw(8) << r
                  << std::setw(14) << std::fixed << std::setprecision(4) << F
                  << std::setw(16) << std::setprecision(6) << pApprox << "\n";
    }
}

static Matrix covarianceToCorrelation(const Matrix& covariance) {
    const int n = static_cast<int>(covariance.size());
    Matrix corr(n, std::vector<double>(n, 0.0));

    std::vector<double> sd(n);
    for (int i = 0; i < n; ++i) sd[i] = std::sqrt(covariance[i][i]);

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            corr[i][j] = covariance[i][j] / (sd[i] * sd[j]);

    return corr;
}

static Matrix submatrix(const Matrix& A, const std::vector<int>& idx) {
    Matrix B(idx.size(), std::vector<double>(idx.size()));
    for (std::size_t i = 0; i < idx.size(); ++i)
        for (std::size_t j = 0; j < idx.size(); ++j)
            B[i][j] = A[idx[i]][idx[j]];
    return B;
}

static void printGVIF(const OLSResult& model,
                      const std::vector<TermGroup>& groups) {
    // car::vif() for lm models is based on the coefficient correlation matrix,
    // excluding the intercept.
    const int q = model.p - 1;

    Matrix covariance(q, std::vector<double>(q));
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j)
            covariance[i][j] = model.xtxInverse[i+1][j+1] * model.sigma2;

    Matrix corr = covarianceToCorrelation(covariance);
    const double detFull = determinant(corr);

    std::cout << "\n=== Final model GVIF ===\n";
    std::cout << std::left << std::setw(34) << "Term"
              << std::right << std::setw(14) << "GVIF"
              << std::setw(8) << "Df"
              << std::setw(18) << "GVIF^(1/(2Df))" << "\n";

    for (const auto& group : groups) {
        std::vector<int> idx;
        for (int col : group.columns) {
            if (col == 0) continue;
            idx.push_back(col - 1);
        }
        if (idx.empty()) continue;

        std::set<int> idxSet(idx.begin(), idx.end());
        std::vector<int> other;
        for (int i = 0; i < q; ++i)
            if (!idxSet.count(i)) other.push_back(i);

        const double detTerm = determinant(submatrix(corr, idx));
        const double detOther = determinant(submatrix(corr, other));
        const double gvif = detTerm * detOther / detFull;
        const int df = static_cast<int>(idx.size());
        const double adjusted = std::pow(gvif, 1.0 / (2.0 * df));

        std::cout << std::left << std::setw(34) << group.name
                  << std::right << std::setw(14)
                  << std::fixed << std::setprecision(6) << gvif
                  << std::setw(8) << df
                  << std::setw(18) << adjusted << "\n";
    }
}

static void printConfidenceIntervals(const Design& design,
                                     const OLSResult& model) {
    const double t = tCritical95(model.dfResidual);

    std::cout << "\n=== Final model coefficients and 95% confidence intervals ===\n";
    std::cout << std::left << std::setw(38) << "Term"
              << std::right << std::setw(13) << "Estimate"
              << std::setw(13) << "Lower"
              << std::setw(13) << "Upper" << "\n";

    for (int j = 0; j < model.p; ++j) {
        const double se = std::sqrt(model.sigma2 * model.xtxInverse[j][j]);
        const double lo = model.beta[j] - t * se;
        const double hi = model.beta[j] + t * se;

        std::cout << std::left << std::setw(38) << design.names[j]
                  << std::right << std::fixed << std::setprecision(6)
                  << std::setw(13) << model.beta[j]
                  << std::setw(13) << lo
                  << std::setw(13) << hi << "\n";
    }
}

static void printTopCooks(const Design& design, const OLSResult& model) {
    struct Item {
        int row;
        double cook;
        double leverage;
        double studentized;
    };

    std::vector<Item> items;
    const double sigma = std::sqrt(model.sigma2);

    int countStud = 0, countLev = 0, countCook = 0;
    const double levCut = 2.0 * model.p / model.n;
    const double cookCut = 4.0 / model.n;

    for (int i = 0; i < model.n; ++i) {
        const double h = quadraticForm(design.X[i], model.xtxInverse);
        const double r = model.residuals[i]
            / (sigma * std::sqrt(std::max(1e-15, 1.0 - h)));
        const double cook = (r*r / model.p)
            * (h / std::max(1e-15, 1.0 - h));

        if (std::abs(r) > 3.0) ++countStud;
        if (h > levCut) ++countLev;
        if (cook > cookCut) ++countCook;

        items.push_back({i + 1, cook, h, r});
    }

    std::sort(items.begin(), items.end(),
              [](const Item& a, const Item& b) { return a.cook > b.cook; });

    std::cout << "\n=== Influence diagnostics ===\n";
    std::cout << "|studentized residual| > 3: " << countStud << "\n";
    std::cout << "High leverage > " << levCut << ": " << countLev << "\n";
    std::cout << "Cook's D > " << cookCut << ": " << countCook << "\n";

    std::cout << "\nTop five observations by Cook's distance:\n";
    std::cout << "row\tCookD\t\tleverage\tstudentized\n";
    for (int i = 0; i < 5; ++i) {
        const auto& x = items[i];
        std::cout << x.row << "\t"
                  << std::fixed << std::setprecision(8) << x.cook << "\t"
                  << x.leverage << "\t" << x.studentized << "\n";
    }
}

static std::vector<double> predictionRowModel2(
    double distance, double prep, double experience,
    const std::string& vehicle, const std::string& timeOfDay,
    const std::string& weather, const std::string& traffic,
    double dMean, double pMean, double eMean) {

    const double dc = distance - dMean;
    const double pc = prep - pMean;
    const double ec = experience - eMean;

    const double car = vehicle == "Car";
    const double scooter = vehicle == "Scooter";
    const double afternoon = timeOfDay == "Afternoon";
    const double evening = timeOfDay == "Evening";
    const double morning = timeOfDay == "Morning";
    const double night = timeOfDay == "Night";

    return {
        1.0, dc, car, scooter, pc,
        afternoon, evening, morning, night,
        ec,
        static_cast<double>(weather == "Clear"),
        static_cast<double>(weather == "Foggy"),
        static_cast<double>(weather == "Rainy"),
        static_cast<double>(weather == "Snowy"),
        static_cast<double>(weather == "Windy"),
        static_cast<double>(traffic == "High"),
        static_cast<double>(traffic == "Low"),
        static_cast<double>(traffic == "Medium"),
        dc*car, dc*scooter,
        pc*afternoon, pc*evening, pc*morning, pc*night
    };
}

int main(int argc, char* argv[]) {
    try {
        const std::string csvPath =
            argc >= 2 ? argv[1] : "Food_Delivery_Times.csv";

        const auto rows = loadData(csvPath);
        if (rows.empty()) throw std::runtime_error("No usable observations.");

        std::vector<double> distance, prep, experience, delivery;
        std::vector<double> logDelivery, sqrtDelivery;

        for (const auto& r : rows) {
            distance.push_back(r.distance);
            prep.push_back(r.prep);
            experience.push_back(r.experience);
            delivery.push_back(r.delivery);
            logDelivery.push_back(std::log(r.delivery));
            sqrtDelivery.push_back(std::sqrt(r.delivery));
        }

        const double dMean = mean(distance);
        const double pMean = mean(prep);
        const double eMean = mean(experience);

        std::cout << std::fixed << std::setprecision(6);

        std::cout << "\n=== Descriptive means ===\n";
        std::cout << "Distance_km:            " << dMean << "\n";
        std::cout << "Preparation_Time_min:   " << pMean << "\n";
        std::cout << "Courier_Experience_yrs: " << eMean << "\n";

        Matrix simpleX(rows.size(), std::vector<double>(2, 1.0));
        for (std::size_t i = 0; i < rows.size(); ++i)
            simpleX[i][1] = rows[i].distance;

        const auto simple = fitOLS(simpleX, delivery);
        printFit("Simple regression: delivery time ~ distance", simple);
        std::cout << "Distance slope: " << simple.beta[1] << "\n";

        const auto baseline = buildBaselineDesign(rows);
        const auto baselineModel = fitOLS(baseline.X, delivery);
        const auto logModel = fitOLS(baseline.X, logDelivery);
        const auto sqrtModel = fitOLS(baseline.X, sqrtDelivery);

        printFit("Multiple regression: all predictors", baselineModel);
        const auto bpBase = breuschPagan(baseline.X, baselineModel);
        std::cout << "Breusch-Pagan LM: " << bpBase.first
                  << ", approximate p=" << bpBase.second << "\n";

        printFit("Log-transformed response model", logModel);
        const auto bpLog = breuschPagan(baseline.X, logModel);
        std::cout << "Breusch-Pagan LM: " << bpLog.first
                  << ", approximate p=" << bpLog.second << "\n";

        std::cout << "\n=== Box-Cox analysis ===\n";
        const double lambdaGrid = boxCoxGridSearch(delivery);
        std::cout << "Best lambda on [-1, 2] by 0.05 grid: "
                  << lambdaGrid << "\n";

        printFit("Square-root-transformed response model", sqrtModel);
        const auto bpSqrt = breuschPagan(baseline.X, sqrtModel);
        std::cout << "Breusch-Pagan LM: " << bpSqrt.first
                  << ", approximate p=" << bpSqrt.second << "\n";

        const auto design1 = buildModel1(rows, dMean, pMean, eMean);
        const auto design2 = buildModel2(rows, dMean, pMean, eMean);
        const auto design3 = buildModel3(rows, dMean, pMean, eMean);

        const auto model1 = fitOLS(design1.X, sqrtDelivery);
        const auto model2 = fitOLS(design2.X, sqrtDelivery);
        const auto model3 = fitOLS(design3.X, sqrtDelivery);

        printFit("Advanced Model 1: Distance x Traffic", model1);
        auto bp1 = breuschPagan(design1.X, model1);
        std::cout << "Breusch-Pagan LM: " << bp1.first
                  << ", approximate p=" << bp1.second << "\n";

        printFit("Advanced Model 2: Distance x Vehicle + Prep x Time of Day", model2);
        auto bp2 = breuschPagan(design2.X, model2);
        std::cout << "Breusch-Pagan LM: " << bp2.first
                  << ", approximate p=" << bp2.second << "\n";

        printFit("Advanced Model 3: Quadratic Distance and Preparation Time", model3);
        auto bp3 = breuschPagan(design3.X, model3);
        std::cout << "Breusch-Pagan LM: " << bp3.first
                  << ", approximate p=" << bp3.second << "\n";

        std::cout << "\n=== Advanced model comparison ===\n";
        std::cout << std::left << std::setw(10) << "Model"
                  << std::right << std::setw(18) << "Adjusted R2"
                  << std::setw(14) << "AIC" << "\n";
        std::cout << std::left << std::setw(10) << "Model 1"
                  << std::right << std::setw(18) << model1.adjustedR2
                  << std::setw(14) << model1.aic << "\n";
        std::cout << std::left << std::setw(10) << "Model 2"
                  << std::right << std::setw(18) << model2.adjustedR2
                  << std::setw(14) << model2.aic << "\n";
        std::cout << std::left << std::setw(10) << "Model 3"
                  << std::right << std::setw(18) << model3.adjustedR2
                  << std::setw(14) << model3.aic << "\n";

        const auto& finalDesign = design2;
        const auto& finalModel = model2;

        std::cout << "\nSelected final model: Model 2 interaction model\n";

        printConfidenceIntervals(finalDesign, finalModel);

        // Group columns into the conceptual terms used in the original
        // Type II ANOVA and GVIF output.
        const std::vector<TermGroup> finalTerms = {
            {"Distance_c", {1}, {18,19}},
            {"Vehicle_Type", {2,3}, {18,19}},
            {"Prep_c", {4}, {20,21,22,23}},
            {"Time_of_Day", {5,6,7,8}, {20,21,22,23}},
            {"Exp_c", {9}, {}},
            {"Weather", {10,11,12,13,14}, {}},
            {"Traffic_Level", {15,16,17}, {}},
            {"Distance_c:Vehicle_Type", {18,19}, {}},
            {"Prep_c:Time_of_Day", {20,21,22,23}, {}}
        };

        printType2Tests(finalModel, finalTerms);
        printGVIF(finalModel, finalTerms);
        printTopCooks(finalDesign, finalModel);

        const auto newX = predictionRowModel2(
            4.0, 25.0, 2.0,
            "Car", "Evening", "Clear", "Medium",
            dMean, pMean, eMean
        );

        const double fitSqrt = dot(newX, finalModel.beta);
        const double hNew = quadraticForm(newX, finalModel.xtxInverse);
        const double t = tCritical95(finalModel.dfResidual);
        const double predSE = std::sqrt(finalModel.sigma2 * (1.0 + hNew));

        const double lowerSqrt = fitSqrt - t * predSE;
        const double upperSqrt = fitSqrt + t * predSE;

        const double fit = fitSqrt * fitSqrt;
        const double lower = lowerSqrt * lowerSqrt;
        const double upper = upperSqrt * upperSqrt;

        std::cout << "\n=== Prediction example (minutes) ===\n";
        std::cout << "Distance=4 km, Prep=25 min, Experience=2 years, "
                     "Vehicle=Car, Time=Evening, Weather=Clear, Traffic=Medium\n";
        std::cout << "fit = " << fit
                  << ", lwr = " << lower
                  << ", upr = " << upper << "\n";

        const double targetFit = 45.96152;
        const double targetLower = 30.22943;
        const double targetUpper = 64.97740;

        std::cout << "\n=== Verification against Python/R result ===\n";
        std::cout << "C++:    " << fit << " [" << lower << ", " << upper << "]\n";
        std::cout << "Target: " << targetFit << " ["
                  << targetLower << ", " << targetUpper << "]\n";
        std::cout << "Absolute fit difference: "
                  << std::abs(fit - targetFit) << "\n";

        if (std::abs(fit - targetFit) < 0.001)
            std::cout << "PASS: C++ port reproduces the Python/R prediction.\n";
        else
            std::cout << "WARNING: prediction does not match target closely.\n";

        std::cout << "\nNote: exact Shapiro-Wilk and graphical diagnostics "
                     "remain in project.py.\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
