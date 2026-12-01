
//---------------------------------------------------------------------------------------------------------
//
//          Este código calcula la componentes de densidad espectral de momento lineal radiado considerando 
//          sólo la interacción de la respuesta dipolar eléctrica con la dipolar magnética, primer término 
//          homopolar, y la interacción de la respuesta dipolar eléctrica con la cuadrupolar eléctrica, 
//          primer contribución heteropolar. El cálculo se hace unidades del sistema interacional dado que
//          las funciones utilizadas en este código no presentan problemas para valores pequeños o grandes.
//
//          Para compilar:
//              g++ -o RLMD_NTSPA_Si.out RLMD_NTSPA_Si.cpp Faddeeva.cc -lm -lcomplex_bessel -fopenmp
//          Para ejecutar:
//              ./RLMD_NTSPA_Si.out
//
//                                                                              - Eduardo E. Viveros-Armas
//
//          NOTAS:
//
//---------------------------------------------------------------------------------------------------------

#include <iostream>
#include <fstream>
#include <filesystem>                                   //  Para manejar directorios (carpeta donde se guardarán los resultados)
#include <cmath>                                        //  Para operaciones matemáticas simples
#include <vector>                                       //  Para generar y manejar arreglos (vectores)
#include <complex>                                      //  Para manejar números complejos
#include <chrono>                                       //  Para cronometrar el tiempo de cómputo
#include <boost/math/special_functions/bessel.hpp>      //  Para usar la función modificada de Bessel del segundo tipo
#include <complex_bessel_bits/sph_besselFunctions.h>    //  Para usar las funciones esféricas de Bessel y Hankel
#include <omp.h>                                        //  Para paralelizar cálculos (generación de tablas)
#include "Faddeeva.hh"                                  //  Para la función de Faddeeva del modelo de Brendel-Bormann 

using namespace boost::math;
using namespace sp_bessel;
using namespace std;

// ---------- CONSTANTES ----------

double Pi           = boost::math::constants::pi<double>();
double hbar         = 4.135667731/(2*Pi) ;                  //  Constante de Plank reducida en eV*fs
double cluz         = 299.792458;                           //  Rapidez de la luz en nm/fs
double hbarcluz     = hbar*cluz;                            //  Constante de Plank reducida por la rapidez de la luz en eV*nm
double hbaromega_p  = 13.14;                                //  Frecuencia de plasma por la constante de Planck en eV
double hbargamma    = 0.197;                                //  Dammping por la constante de Planck en eV
double alphafina    = 1/137.035999139;                      //  Constante de estructura fina

//---------- FUNCIONES AUXILIARES Y MATERIALES ----------

extern complex<double> Faddeeva::w(complex<double> z, double relerr);

complex<double> hbara(double hbarGamma, double hbaromega){
    return hbaromega*sqrt(1 + sqrt(1.0 + pow(hbarGamma/hbaromega,2.0)))/sqrt(2.0) + 1i*hbaromega*sqrt(-1.0 + sqrt(1.0 + pow(hbarGamma/hbaromega,2.0)))/sqrt(2.0);
}

complex<double> JiBB(double hbaromegap, double pesof, double hbarGamma, double hbaromega0, double sigma, double hbaromega){
    return (1i*pesof*pow(hbaromegap,2.0)*sqrt(Pi)/(2*sqrt(2)*hbara(hbarGamma, hbaromega)*sigma))*(Faddeeva::w((hbara(hbarGamma,hbaromega) - hbaromega0)/(sqrt(2.0)*sigma),0.0)+Faddeeva::w((hbara(hbarGamma,hbaromega) + hbaromega0)/(sqrt(2.0)*sigma),0.0));
}

//  Función dieléctrica del modelo de Brendel - Bormann para Silicio
complex<double> epsilon_BB_Si(double hbaromega){
        return 1.0  + JiBB(10, 8.005e-2, 1.0e-3, 3.468, 1.265e-1, hbaromega) +
                JiBB(10, 2.057e-1, 1.0e-3, 2.258, 1.702e-1, hbaromega) +
                JiBB(10, 4.841e-1, 1.0e-3, 4.085, 4.152e-1, hbaromega) +
                JiBB(10, 1.787e-2, 1.0e-3, 4.259, 5.633e-2, hbaromega) +
                JiBB(10, 7.002e-1, 1.0e-3, 5.047, 1.002,    hbaromega) +
                JiBB(10, 9.498e-3, 1.0e-3, 5.337, 1.143e-1, hbaromega) +
                JiBB(10, 5.448e-1, 1.0e-3, 8.361, 1.732,    hbaromega) +
                JiBB(10, 1.658e-1, 1.0e-3, 3.722, 2.407e-1, hbaromega) +
                JiBB(10, 3.795e-2, 1.0e-3, 3.400, 6.341e-2, hbaromega) +
                JiBB(10, 1.557e-2, 1.0e-3, 5.200, 2.547e-1, hbaromega);
}

//  Índice de refracción del modelo de Brendel-Bormann para Silicio
complex<double> N_BB_Si(double hbaromega){
    return complex<double>(sqrt(epsilon_BB_Si(hbaromega)));
}

//  Factor de Lorentz
double gammaLorentz(double beta){
    return 1. / sqrt(1. - pow(beta,2.));
}

//  Parámetro de tamaño
double x_tam(double hbaromega, double a){
    return hbaromega*a/hbarcluz;
}
//  Unidad imaginaria de un índice
complex<double> i_m(int m){
    if (m == 0 || m % 2 == 0) {
        return 1i; // 1i para m = 0 o m par
    } else {
        return 1; // 1 para m impar
    }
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
    return -1.*(RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-N_BB_Si(hbaromega)*RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-N_BB_Si(hbaromega)*RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}
//  Coeficiente de multipolos magnéticos
complex<double> tlM(int l, double hbaromega, double a){
    return -1.*(N_BB_Si(hbaromega)*RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (N_BB_Si(hbaromega)*RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}


//---------- DEFINICIÓN DE LOS COEFICIENTES DE MIE EN LA APROXIMACIÓN NO TRIVIAL DE PARTÍCULA PEQUEÑA----------

//  Coeficiente de multipolos eléctricos
complex<double> tlEapp(int l, double hbaromega, double a){
    if (l==1){
        return (2.0/3.0)*((epsilon_BB_Si(hbaromega) - 1.0)/(epsilon_BB_Si(hbaromega) + 2.0))*pow(x_tam(hbaromega,a),3.0) + 
               (2.0/5.0)*((epsilon_BB_Si(hbaromega) - 2.0)*(epsilon_BB_Si(hbaromega) - 1.0)/pow((epsilon_BB_Si(hbaromega) + 2.0),2.0))*pow(x_tam(hbaromega,a),5.0);
    } else if (l==2){
        return (1.0/15.0)*((epsilon_BB_Si(hbaromega) - 1.0)/(2.0*epsilon_BB_Si(hbaromega) + 3.0))*pow(x_tam(hbaromega,a),5.0);
    } else {
        return 0.0;
    }
}

//  Coeficiente de multipolos magnéticos
complex<double> tlMapp(int l, double hbaromega, double a){
    if (l==1){
        return (epsilon_BB_Si(hbaromega) - 1.0)*pow(x_tam(hbaromega,a),5.0)/45.0;
    } else {
        return 0.0;
    }
}


//---------- DEFINICIÓN DE LAS FUNCIONES ESPECTRALES AUXILIARES SIMPLIFICADAS----------

//  Función espectral auxiliar simplificada eléctrica
complex<double> FEASelectrica(int l, int m, double a, double b, double beta, double hbaromega, double r){
    if(hbaromega>=0){
        return i_m(m)*tlE(l,hbaromega,a)*boost::math::cyl_bessel_k(m,abs(hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(1i*hbaromega*r/hbarcluz);
    } 
    else{
        return conj(i_m(m)*tlE(l,-1.*hbaromega,a)*boost::math::cyl_bessel_k(m,abs(-1.*hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(-1.*1i*hbaromega*r/hbarcluz));
    }
}
//  Función espectral auxiliar simplificada magnética
complex<double> FEASmagnetica(int l, int m, double a, double b, double beta, double hbaromega, double r){
    if(hbaromega>=0){
        return i_m(m)*tlM(l,hbaromega,a)*boost::math::cyl_bessel_k(m,abs(hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(1i*hbaromega*r/hbarcluz);
    } 
    else{
        return conj(i_m(m)*tlM(l,-1.*hbaromega,a)*boost::math::cyl_bessel_k(m,abs(-1.*hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(-1.*1i*hbaromega*r/hbarcluz));
    }
}


int main() {

    int l, m;                   //  Orden de la función espectral auxiliar simplificada
    double a, b, beta;          //  Parámetros variables del problema
    const double r = cluz/2;    //  Radio de integración de la superficie: se escoge c/2 para que el pulso generado se centre en t=0.5 fs

    int N;                          //  Número de datos para una partición homogénea en frecuencias
    double hbaromega_min, hbaromega_max;               //  Intervalo de tiempo para acotar el número de datos en Mathematica y pueda procesarlos

    // Obtener los parámetros físicos del sistema
    cout << "Introduce el valor del radio a: ";
    cin >> a;
    cout << "Introduce el valor del parámetro de impacto b: ";
    cin >> b;
    cout << "Introduce el valor de la rapidez relativa del electrón beta: ";
    cin >> beta;
    cout << "Introduce el valor mínimo del intervalo de energía [eV]: ";
    cin >> hbaromega_min;
    cout << "Introduce el valor máximo del intervalo de energía [eV]: ";
    cin >> hbaromega_max;
    cout << "Introduce el número de datos para la partición homogénea del dominio: ";
    cin >> N;

    auto start = chrono::high_resolution_clock::now();  //  Inicia el cronómetro de ejecución de cálculos

    //---------- Valores de las FEAS en la partición del dominio espectral ----------
    vector<double> freq_domain_values(N);
    vector<complex<double>> OmegaE10_values_in_freq_domain(N);
    vector<complex<double>> OmegaE11_values_in_freq_domain(N);
    vector<complex<double>> OmegaM11_values_in_freq_domain(N);
    vector<complex<double>> OmegaE20_values_in_freq_domain(N);
    vector<complex<double>> OmegaE21_values_in_freq_domain(N);
    vector<complex<double>> OmegaE22_values_in_freq_domain(N);

    double delta_omega= (hbaromega_max-hbaromega_min)/(hbar*N);
    #pragma omp parallel for
    for(int j = 0; j < N; j++) {
        double omega = (hbaromega_min/hbar) + j*delta_omega + numeric_limits<double>::epsilon();
        freq_domain_values[j] = hbar*omega;
        OmegaE10_values_in_freq_domain[j] = FEASelectrica(1, 0, a, b, beta, hbar*omega, r);
        OmegaE11_values_in_freq_domain[j] = FEASelectrica(1, 1, a, b, beta, hbar*omega, r);
        OmegaM11_values_in_freq_domain[j] = FEASmagnetica(1, 1, a, b, beta, hbar*omega, r);
        OmegaE20_values_in_freq_domain[j] = FEASelectrica(2, 0, a, b, beta, hbar*omega, r);
        OmegaE21_values_in_freq_domain[j] = FEASelectrica(2, 1, a, b, beta, hbar*omega, r);
        OmegaE22_values_in_freq_domain[j] = FEASelectrica(2, 2, a, b, beta, hbar*omega, r);
    }

    // Calcular las componentes de la fuerza de retroceso en aproximación dipolar
    vector<double> Contribucion_espectral_al_momento_lineal_DEDM_X(N);
    vector<double> Contribucion_espectral_al_momento_lineal_DEDM_Z(N);
    vector<double> Contribucion_espectral_al_momento_lineal_DEQE_X(N);
    vector<double> Contribucion_espectral_al_momento_lineal_DEQE_Z(N);
    vector<double> Contribucion_espectral_al_momento_lineal_X(N);
    vector<double> Contribucion_espectral_al_momento_lineal_Z(N);

    const double factor_rel = 6/(beta*beta*beta*gammaLorentz(beta)*gammaLorentz(beta));

    #pragma omp parallel for
    for (int j = 0; j<N ; j++){
        Contribucion_espectral_al_momento_lineal_DEDM_X[j] =  factor_rel*real(OmegaE10_values_in_freq_domain[j]*conj(OmegaM11_values_in_freq_domain[j]))/gammaLorentz(beta);    //    Componente transversal dipolo eléctrico - dipolo magnético
        Contribucion_espectral_al_momento_lineal_DEDM_Z[j] = -factor_rel*real(OmegaE11_values_in_freq_domain[j]*conj(OmegaM11_values_in_freq_domain[j]));                       //    Componente longitudinal dipolo eléctrico - dipolo magnético
        Contribucion_espectral_al_momento_lineal_DEQE_X[j] = factor_rel*real(2.0*OmegaE20_values_in_freq_domain[j]*conj(OmegaE11_values_in_freq_domain[j]) - 
                                                           2.0*(2.0 - beta*beta)*OmegaE21_values_in_freq_domain[j]*conj(OmegaE10_values_in_freq_domain[j]) + 
                                                                                 OmegaE22_values_in_freq_domain[j]*conj(OmegaE11_values_in_freq_domain[j]))/(beta*beta*gammaLorentz(beta)); //    Componente transversal dipolo eléctrico - cuadrupolo eléctrico
        Contribucion_espectral_al_momento_lineal_DEQE_Z[j] = -factor_rel*real(8.0*(1.0 - beta*beta)*OmegaE20_values_in_freq_domain[j]*conj(OmegaE10_values_in_freq_domain[j]) + 
                                                                                  (2.0 - beta*beta)*OmegaE21_values_in_freq_domain[j]*conj(OmegaE11_values_in_freq_domain[j]))/(beta*beta); //    Componente longitudinal dipolo eléctrico - cuadrupolo eléctrico
        Contribucion_espectral_al_momento_lineal_X[j] = Contribucion_espectral_al_momento_lineal_DEDM_X[j] + Contribucion_espectral_al_momento_lineal_DEQE_X[j];
        Contribucion_espectral_al_momento_lineal_Z[j] = Contribucion_espectral_al_momento_lineal_DEDM_Z[j] + Contribucion_espectral_al_momento_lineal_DEQE_Z[j];
    }

    // Obtén la ruta del directorio actual
    filesystem::path currentPath = filesystem::current_path();

    // Define el nombre de la subcarpeta
    string subfolderName = "RLMD in NTSPA for Si";

    // Crea la ruta de la subcarpeta dentro del directorio actual
    std::filesystem::path folderPath = currentPath / subfolderName;// Define la ruta de la carpeta donde quieres guardar los archivos

    // Asegúrate de que la carpeta existe (si no, la crea automáticamente)
    if (!std::filesystem::exists(folderPath)) {
        std::filesystem::create_directory(folderPath);
        std::cout << "Carpeta creada: " << folderPath << std::endl;
    }

    // Usa un std::ostringstream para construir el nombre del archivo con formato adecuado
    ostringstream nombre_archivo;
    nombre_archivo  <<  "RLMD_NTSPA_Si_N" << fixed << setprecision(1) << N
                    <<  "_a"    << fixed << setprecision(1) << a 
                    <<  "_b"    << fixed << setprecision(1) << b
                    << "_beta"  << fixed << setprecision(2) << beta << ".txt";

    // Define el nombre y la ruta completa del archivo .txt
    filesystem::path filePath= folderPath / nombre_archivo.str();

    // Abrir el archivo .txt para escribir
    ofstream archivo(filePath);
        archivo << "N="     << N << "\t"
                << "a="     << a << "\t"
                << "b="     << b << "\t"
                << "beta="  << beta << "\n";
        archivo << "hbaromega [eV]" << "\t" << "dP_x_tot" << "\t" << "dP_z_tot" << "\t" << "dP_x_DEDM" << "\t" << "dP_z_DEDM" << "\t" << "dP_x_DEQE" << "\t" << "dP_z_DEQE" << "\n";
    for (int i = 0; i < N; i++) {
        archivo << freq_domain_values[i] << "\t" << Contribucion_espectral_al_momento_lineal_X[i]       << "\t" << Contribucion_espectral_al_momento_lineal_Z[i]
                                         << "\t" << Contribucion_espectral_al_momento_lineal_DEDM_X[i]  << "\t" << Contribucion_espectral_al_momento_lineal_DEDM_Z[i] 
                                         << "\t" << Contribucion_espectral_al_momento_lineal_DEQE_X[i]  << "\t" << Contribucion_espectral_al_momento_lineal_DEQE_Z[i] << "\n";
    }
    archivo.close();

    auto stop = chrono::high_resolution_clock::now();   //  Para el cronómetro de ejecución de cálculos
    auto duration = chrono::duration_cast<chrono::microseconds>(stop - start)/pow(10.,6.);

    cout << "Resultados guardados en " << nombre_archivo.str() << endl;
    cout << "Tiempo de cómputo: " << duration.count() << " segundos" << endl;

    return 0;
}