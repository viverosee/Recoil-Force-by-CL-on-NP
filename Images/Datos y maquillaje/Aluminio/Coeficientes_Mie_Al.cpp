/*
    El siguiete código calcula los coeficientes de Mie para una nanopartícula de Aluminio utilizando el modelo de Brendel-Bormann
    para la función dieléctrica causal del Aluminio.

    Se implementan las funciones de Faddeeva programadas por el Dr. Steve G. Johnson del departamento de Matemáticas aplicadas y
    Física del MIT, así como los datos calculados por el M. en C. Daniel Espinosa González

    Para compilar:
        g++ -o Coeficientes_Mie_Al.out Coeficientes_Mie_Al.cpp Faddeeva.cc -lm -lcomplex_bessel 
    Para ejecutar:
        ./Coeficientes_Mie_Al.out

    NOTAS:
        no hay notas
*/


//---------- Intro de qué va el código ----------

#include <iostream>
#include <fstream>
#include <cmath>                                        //  Para operaciones matemáticas simples
#include <vector>                                       //  Para generar y manejar arreglos (vectores)
#include <complex>                                      //  Para manejar números complejos
#include <chrono>                                       //  Para cronometrar el tiempo de cómputo
#include <algorithm>                                    //  Para hacer el corrimiento pre y post FFTW
#include <boost/math/special_functions/bessel.hpp>      //  Para la función modificada de Bessel del segundo tipo
#include <complex_bessel_bits/sph_besselFunctions.h>    //  Para las funciones esféricas de Bessel y Hankel
#include "Faddeeva.hh"                                  //  Para la función de Faddeeva del modelo de Brendel-Bormann 


using namespace boost::math;
using namespace sp_bessel;
using namespace std;

//---------- CONSTANTES ----------

double Pi = boost::math::constants::pi<double>();
double hbar         = 4.135667731/(2*Pi) ;                  //  Constante de Plank reducida en eV*fs
double cluz         = 299.792458;                           //  Rapidez de la luz en nm/fs
double hbarcluz     = hbar*cluz;                            //  Constante de Plank reducida por la rapidez de la luz en eV*nm
double alphafina    = 1/137.035999139;                      //  Constante de estructura fina

//  Función dieléctrica del modelo de Drude
complex<double> Ji_Drude(double hbaromegap, double pesof, double hbarGamma, double hbaromega){
    return -1.0*(pow(hbaromegap,2.)*pesof)/ (hbaromega * (hbaromega + 1i*hbarGamma));
}

extern complex<double> Faddeeva::w(complex<double> z, double relerr);

complex<double> hbara(double hbarGamma, double hbaromega){
    return hbaromega*sqrt(1 + sqrt(1.0 + pow(hbarGamma/hbaromega,2.0)))/sqrt(2.0) + 1i*hbaromega*sqrt(-1.0 + sqrt(1.0 + pow(hbarGamma/hbaromega,2.0)))/sqrt(2.0);
}

complex<double> JiBB(double hbaromegap, double pesof, double hbarGamma, double hbaromega0, double sigma, double hbaromega){
    return (1i*pesof*pow(hbaromegap,2.0)*sqrt(Pi)/(2*sqrt(2)*hbara(hbarGamma, hbaromega)*sigma))*(Faddeeva::w((hbara(hbarGamma,hbaromega) - hbaromega0)/(sqrt(2.0)*sigma),0.0)+Faddeeva::w((hbara(hbarGamma,hbaromega) + hbaromega0)/(sqrt(2.0)*sigma),0.0));
}

complex<double> epsilon_BB_Al(double hbaromega){
    if(hbaromega>0){
        return 1.0  +   Ji_Drude(15.6, 7.101e-1, 1.013e-1, hbaromega) +
                JiBB(15.6, 1.985e-2, 1.005e-3, 1.556,    1.060e-1, hbaromega) +
                JiBB(15.6, 3.608e-3, 1.0e-3,   1.427,    6.471e-2, hbaromega) +
                JiBB(15.6, 1.375e-1, 1.692,    1.769,    1.521e-3, hbaromega) +
                JiBB(15.6, 6.067e-3, 1.002e-3, 5.225e-1, 1.549e-1, hbaromega) +
                JiBB(15.6, 4.545e-2, 3.261e-1, 2.430,    1.985,    hbaromega) +
                JiBB(15.6, 4.765e-2, 5.709e-1, 1.745,    1.086e-2, hbaromega);
    } else if(hbaromega == 0){
        return 1.0;
    } else {
        return conj(1.0  +   Ji_Drude(15.6, 7.101e-1, 1.013e-1, hbaromega) +
                JiBB(15.6, 1.985e-2, 1.005e-3, 1.556,    1.060e-1, hbaromega) +
                JiBB(15.6, 3.608e-3, 1.0e-3,   1.427,    6.471e-2, hbaromega) +
                JiBB(15.6, 1.375e-1, 1.692,    1.769,    1.521e-3, hbaromega) +
                JiBB(15.6, 6.067e-3, 1.002e-3, 5.225e-1, 1.549e-1, hbaromega) +
                JiBB(15.6, 4.545e-2, 3.261e-1, 2.430,    1.985,    hbaromega) +
                JiBB(15.6, 4.765e-2, 5.709e-1, 1.745,    1.086e-2, hbaromega));
    }
}

//  Índice de refracción del modelo de Brendel-Bormann para Silicio
complex<double> N_BB_Al(double hbaromega){
    return complex<double>(sqrt(epsilon_BB_Al(hbaromega)));
}

//  Parámetro de tamaño
double x_tam(double hbaromega, double a){
    return hbaromega*a/hbarcluz;
}

//---------- DEFINICIÓN DE LAS FUNCIONES DE RICCATI-BESSEL ----------

//  Función psi_l
complex<double> RB_psi(int l, complex<double> z){
    return z*sph_besselJ(l,z);
}
//  Función xi_l
complex<double> RB_xi(int l, complex<double> z){
    return z*1i*sph_hankelH1(l,z);
}
//  Derivada de la función psi_l
complex<double> D_RB_psi(int l, complex<double> z){
    return z*(double(l)*sph_besselJ(l-1,z)/double(2*l+1)-double(l+1)*sph_besselJ(l+1,z)/double(2*l+1))+sph_besselJ(l,z);
}
//  Derivada de la función xi_l
complex<double> D_RB_xi(int l, complex<double> z){
    return z*(double(l)*1i*sph_hankelH1(l-1,z)/double(2*l+1)-double(l+1)*1i*sph_hankelH1(l+1,z)/double(2*l+1))+1i*sph_hankelH1(l,z);
}


//---------- DEFINICIÓN DE LOS COEFICIENTES DE MIE ----------

//  Coeficiente de multipolos eléctricos
complex<double> tlE(int l, double hbaromega, double a){
    return -1.*(RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))-N_BB_Al(hbaromega)*RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))-N_BB_Al(hbaromega)*RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}
//  Coeficiente de multipolos magnéticos
complex<double> tlM(int l, double hbaromega, double a){
    return -1.*(N_BB_Al(hbaromega)*RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (N_BB_Al(hbaromega)*RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_BB_Al(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}



int main() {
    int N;
    double hbaromega_min, hbaromega_max; // Intervalo de energías para acotar el número de datos en Mathematica y pueda procesarlos
    double a; 

    cout << "Introduce el valor mínimo del intervalo de energía [eV]: ";
    cin >> hbaromega_min;
    cout << "Introduce el valor máximo del intervalo de energía [eV]: ";
    cin >> hbaromega_max;
    cout << "Introduce el número de datos para la partición: ";
    cin >> N;
    cout << "Introduce el valor del radio a [nm]: ";
    cin >> a;


    auto start = chrono::high_resolution_clock::now();

    //---------- Particiones de los dominios espectral ----------
    vector<double> freq_domain_values(N);
    vector<complex<double>> epsilon_values_in_freq_domain(N);
    vector<complex<double>> aMie_values_in_freq_domain(N);
    double delta_omega = (hbaromega_max-hbaromega_min)/(hbar*N);
    for(int r = 0; r < N; ++r) {
        double omega = hbaromega_min/hbar + r*delta_omega;
        freq_domain_values[r] = hbar*omega; 
        epsilon_values_in_freq_domain[r] = epsilon_BB_Al(hbar*omega);
        aMie_values_in_freq_domain[r]    = tlE(1, hbar*omega, a);
    }

    // Guardar los resultados en un archivo .txt
    ofstream file1("epsilon_BB_Al.txt");
    for (int i = 0; i < N; i++) {
        file1 <<  freq_domain_values[i] << " " << epsilon_values_in_freq_domain[i].real() << " " << epsilon_values_in_freq_domain[i].imag() << "\n";
    }
    file1.close();

    ofstream file2("Coeficiente_Mie_a_results.txt");
    for (int i = 0; i < N; i++) {
        file2 <<  freq_domain_values[i] << " " << aMie_values_in_freq_domain[i].real() << " " << aMie_values_in_freq_domain[i].imag() << "\n";
    }
    file2.close();


    auto stop = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::microseconds>(stop - start)/pow(10,6);

    cout << "Resultados guardados en epsilon_BB_Al.txt y Coeficiente_Mie_a_results.txt" << endl;
    cout << "Tiempo de cómputo: " << duration.count() << " segundos" << endl;

    return 0;
}