#ifndef POLYNOMIAL_H
#define POLYNOMIAL_H

#include <iostream> 
#include <vector>
#include <fstream>
#include <stdexcept>

class Polynomial {
private:
	std::vector<double> coefficients;
public:
	Polynomial();
	Polynomial(std::vector<double>);
	Polynomial(const Polynomial&);
	Polynomial(Polynomial&&);
	~Polynomial();

	Polynomial& operator=(const Polynomial&);
	Polynomial& operator=(Polynomial&&);

	bool operator==(const Polynomial&);
	Polynomial operator*(const Polynomial&);
	Polynomial operator*(const double&);
	Polynomial& operator+=(const Polynomial&);
	Polynomial& operator-=(const Polynomial&);
	Polynomial operator+(const Polynomial&);
	Polynomial operator-(const Polynomial&);

	bool is_zero() const;
	double leading_coefficient() const;
	int32_t deg() const;
	void cnvrsn_stndrd_form();
	void divmod(const Polynomial&, Polynomial&, Polynomial&);
	Polynomial quotient(const Polynomial&);
	Polynomial remainder(const Polynomial&);

	friend std::ostream& operator<<(std::ostream&, const Polynomial&);

};

#endif