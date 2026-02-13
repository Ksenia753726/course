#include "polynomial.h"

Polynomial::Polynomial() {
	this->coefficients = std::vector<double>{ 0 };
}
Polynomial::Polynomial(std::vector<double> coeff_) {
	for (int32_t i{}; i < coeff_.size(); ++i) {
		this->coefficients.push_back(coeff_[i]);
	}
	this->cnvrsn_stndrd_form();
}
Polynomial::Polynomial(const Polynomial& init) {
	for (int32_t i{}; i < init.coefficients.size(); ++i) {
		this->coefficients.push_back(init.coefficients[i]);
	}
}
Polynomial::Polynomial(Polynomial&& init) : coefficients(std::move(init.coefficients)) {}
Polynomial::~Polynomial() {
	this->coefficients.clear();
}

Polynomial& Polynomial::operator=(const Polynomial& rhs) {
	if (this != &rhs) {
		this->coefficients.clear();
		for (int32_t i{}; i < rhs.coefficients.size(); ++i) {
			this->coefficients.push_back(rhs.coefficients[i]);
		}
	}
	return *this;
}
Polynomial& Polynomial::operator=(Polynomial&& rhs) {
	if (this != &rhs) {
		this->coefficients.clear();
		for (int32_t i{}; i < rhs.coefficients.size(); ++i) {
			this->coefficients.push_back(rhs.coefficients[i]);
		}
	}
	rhs.coefficients.clear();
	return *this;
}



bool Polynomial::operator==(const Polynomial& rhs) {
	return this->coefficients == rhs.coefficients;
}
Polynomial Polynomial::operator*(const Polynomial& rhs) {
	if (rhs.coefficients.empty() || this->coefficients.empty()) {
		return Polynomial(std::vector<double>(1, 0));
	}
	size_t n = this->coefficients.size();
	size_t m = rhs.coefficients.size();
	std::vector<double> result(n + m - 1, 0);
	for (size_t i{}; i < n; ++i) {
		if (this->coefficients[i] == 0) continue;
		for (size_t j{}; j < m; ++j) {
			if (rhs.coefficients[j] == 0) continue;
			double sum = result[i + j] + coefficients[i] * rhs.coefficients[j];
			result[i + j] = sum;
		}
	}
	return Polynomial(result);
}
Polynomial Polynomial::operator*(const double& ñ) {
	if (ñ == 0 || this->coefficients.empty()) {
		return Polynomial(std::vector<double>(1, 0));
	}
	std::vector<double> result(coefficients.size());
	for (size_t i{}; i < coefficients.size(); ++i) {
		result[i] = coefficients[i] * ñ;
	}
	return Polynomial(result);
}

Polynomial& Polynomial::operator+=(const Polynomial& rhs){ 
	size_t n = coefficients.size();
	size_t m = rhs.coefficients.size();
	size_t sz = std::max(n, m);
	this->coefficients.resize(sz, 0); 
	for (size_t i{}; i < m; ++i) {
		this->coefficients[i] = this->coefficients[i] + rhs.coefficients[i];
	}
	this->cnvrsn_stndrd_form();
	return *this;
} 
Polynomial& Polynomial::operator-=(const Polynomial& rhs) { 
	size_t n = coefficients.size();
	size_t m = rhs.coefficients.size();
	size_t sz = std::max(n, m);
	this->coefficients.resize(sz, 0);
	for (size_t i{}; i < m; ++i) {
		this->coefficients[i] = this->coefficients[i] - rhs.coefficients[i];
	}
	this->cnvrsn_stndrd_form();
	return *this;
}
Polynomial Polynomial::operator+(const Polynomial& rhs) {
	Polynomial res(*this);
	res += rhs;
	return res;
} Polynomial Polynomial::operator-(const Polynomial& rhs) { 
	Polynomial res(*this);
	res -= rhs;
	return res;
}


int32_t Polynomial::deg() const {
	return this->coefficients.size() - 1;
}
void Polynomial::cnvrsn_stndrd_form() {
	for (size_t i{ this->coefficients.size() - 1 }; i > 0; --i) {
		if (this->coefficients[i] != 0) {
			break;
		}
		this->coefficients.pop_back();
	}
}
std::ostream& operator<<(std::ostream& out,const Polynomial& obj) {
	out << "( ";
	for (int32_t i{}; i < obj.coefficients.size(); ++i) {
		out << obj.coefficients[i] << ' ';
	}
	out << ")";
	return out;
}

double Polynomial::leading_coefficient() const {
	if (this->coefficients.empty()) {
		return 0;
	}
	return this->coefficients[this->deg()];
}
bool Polynomial::is_zero() const {
	for (double c : this->coefficients) {
		if (std::abs(c) > 1e-12) {
			return false;
		}
	}
	return true;
}
void Polynomial::divmod(const Polynomial& divider, Polynomial& quotient, Polynomial& rem) {
	if (divider.is_zero()) {
		throw std::invalid_argument("division by zero polynomial");
	}
	if (this->deg() < divider.deg()) {
		quotient.coefficients = {0};
		rem.coefficients = this->coefficients;
		return;
	}
	Polynomial curr_rem(this->coefficients);
	Polynomial div(divider.coefficients); 
	quotient.coefficients.clear();
	quotient.coefficients.resize(curr_rem.deg() - div.deg() + 1, 0.0);
	while (!curr_rem.is_zero() && curr_rem.deg() >= div.deg()) {
		int32_t deg_diff{ curr_rem.deg() - div.deg() };
		double c{ curr_rem.leading_coefficient() / div.leading_coefficient() };
		Polynomial temp(div.coefficients);
		for (double& coeff : temp.coefficients) {
			coeff *= c;
		}
		temp.coefficients.insert(temp.coefficients.begin(), deg_diff, 0.0); 
		quotient.coefficients[deg_diff] = c;
		curr_rem -= temp; 
		curr_rem.cnvrsn_stndrd_form();
	}
	rem = curr_rem;
}

Polynomial Polynomial::quotient(const Polynomial& div) {
	Polynomial quotient;
	Polynomial rem;
	this->divmod(div, quotient, rem);
	return quotient;
}
Polynomial Polynomial::remainder(const Polynomial& div) {
	Polynomial quotient;
	Polynomial rem;
	this->divmod(div, quotient, rem);
	return rem;
}
