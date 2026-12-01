//---------------------------------------------------------------------------------------------------------
//
//          Este código calcula la componentes transversal (x) y longitudinal (z) de la densidad espectral
//          de momento lineal radiado para una nanopartícula esférica de radio a [nm] que interactúa con un 
//          electrón rápido que viaja con velocidad relativa beta en dirección z y tiene parámetro de impacto
//          b sobre el eje x. Debido a que se utilizan los coeficientes I_{j,l-j}^{l,m} previamente calculados
//          y guardados en el archivo IN31.cpp por el Dr. J. Castrejón-Figueroa, se debe considerar que este 
//          código sólo puede calcular las contribuciones multipolares hasta el orden multipolar l_max=30. 
//          Para mayores contribuciones marcará error o bien se debe amplicar la base de datos IN31.h cargada
//          en la última línea de la sección #include.
//          
//
//          Para compilar:
//              g++ -o RLMED_multipole_expansion_Al.out RLMED_multipole_expansion_Al.cpp IN31.cpp -lm -lcomplex_bessel -fopenmp
//          Para ejecutar:
//              ./RLMED_multipole_expansion_Al.out
//
//                                                                                  -Eduardo E. Viveros-Armas
//
//---------------------------------------------------------------------------------------------------------

#include <iostream>
#include <fstream>
#include <filesystem>                                   //  Para manejar directorios (carpeta donde se guardarán los resultados)
#include <cmath>                                        //  Para operaciones matemáticas simples
#include <vector>                                       //  Para generar y manejar arreglos (vectores)
#include <complex>                                      //  Para manejar números complejos
#include <chrono>                                       //  Para cronometrar el tiempo de cómputo
#include <boost/math/special_functions/bessel.hpp>      //  Para la función modificada de Bessel del segundo tipo
#include <complex_bessel_bits/sph_besselFunctions.h>    //  Para las funciones esféricas de Bessel y Hankel
#include <omp.h>                                        //  Para paralelizar cálculos (generación de tablas)
#include "IN31.h"                                       //  Coeficientes I^{l,m}_{j,l-j} ya calculados por J. Castrejón

using namespace boost::math;
using namespace sp_bessel;
using namespace std;

// ---------- CONSTANTES ----------

double Pi           = boost::math::constants::pi<double>();
double hbar         = 4.135667731/(2*Pi) ;                  //  Constante de Plank reducida en eV*fs
double cluz         = 299.792458;                           //  Rapidez de la luz en nm/fs
double hbarcluz     = hbar*cluz;                            //  Constante de Plank reducida por la rapidez de la luz en eV*nm
double hbaromega_p  = 13.14;                                //  Frecuencia de plasma por la constante de Planck en eV
double hbargamma    = 0.197;                                //  Dammping por la constante de Planck: 0.197 eV
double alphafina    = 1/137.035999139;                      //  Constante de estructura fina

//---------- FUNCIONES AUXILIARES Y MATERIALES ----------

//  Factor de Lorentz
double gammaLorentz(double beta){
    return 1. / sqrt(1. - pow(beta,2.));
}
//  Función dieléctrica del modelo de Drude
complex<double> epsilon_Drude(double hbaromega){
    return 1. - pow(hbaromega_p,2.) / (hbaromega * (hbaromega + 1i*hbargamma));
}
//  Índice de refracción del modelo de Drude
complex<double> N_Drude(double hbaromega){
    return complex<double>(sqrt(epsilon_Drude(hbaromega)));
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

//----------    DEFINICION DE LOS COEFICIENTES V_{l,m}^{(*)} y W_{l,m}^{(*)}    ----------

//  Funciones factorial y doble factorial

double factorial(double numero){
    if (numero == 0.0 || numero == 1.0){
        return 1.0;
    } else if ((fmod(numero,1.0) == 0.0) && (numero > 1.0)){
        return numero*factorial(numero - 1);
    } else {
        return tgamma(numero + 1);
    }
}

double factorial2(int numero){
    if (numero == 0 || numero == 1){
        return 1.0;
    } else if (numero > 1){
        return numero*factorial2(numero - 2);
    } else {
        return pow(-1.0,(numero-1.)/2.0)*numero/factorial2(abs(numero));
    }
}

//  Coeficiente (renormalizado para obtener la constante de estructura fina) de los armónicos esféricos vectoriales

double fbarlm(int l, int m){
    return sqrt(double(2*l + 1)*factorial(l - m)/factorial(l + m));
}

complex<double> unidadim(int j, int m) {
    if ((m % 2) == 0) {
        switch (j % 4) {
            case 0: return 1.0;
            case 1: return -1i;
            case 2: return -1.0;
            case 3: return 1i;
        }
    } else {
        switch (j % 4) {
            case 0: return -1i;
            case 1: return -1.0;
            case 2: return 1i;
            case 3: return 1.0;
        }
    }
    return 0.0;
}

//  Coeficientes reales A_{l,m}^{(*)} y B_{l,m}^{(*)}
double Alm_ast(int l, int m, double beta){  //Checar qué pasa cuando m=-1
    if (m > l){
        return 0.0;
    } else {
        complex<double>  res = 0.;
        if (m >= 0){
            for (int j = m; j <= l; j++){
	            res += unidadim(j,m)*III[l-1][m][j]/(pow(2.*gammaLorentz(beta),j)*factorial(l - j)*factorial((j - m)/2.0)*factorial((j + m)/2.0));
	        }
            return fbarlm(l,m)*factorial2(2*l + 1)*res.real();
        } else {
            return pow(-1.,abs(m))*Alm_ast(l,abs(m),beta);
        }
    }
}

double Blm_ast(int l, int m, double beta){  //Checar qué pasa cuando m=0
    return Alm_ast(l,m+1,beta)*sqrt(double((l+m+1)*(l-m)))-Alm_ast(l,m-1,beta)*sqrt(double((l-m+1)*(l+m)));
}

/*  Coeficientes reales V_{l,m}^{(*)} y W_{l,m}^{(*)}
double Vlm_ast(int l, int m, double beta){
    return Blm_ast(l,m,beta)/(2*l*(l+1)*pow(beta,l+1)*gammaLorentz(beta));
}*/
//  Coeficientes reales \mV_{l,m} y \mW_{l,m}
//  NOTA: Para todo m!=0 la cantidad es el doble de la orignal. Para el valor m==0 es la expresión original.
double Vlm_ast(int l, int m, double beta){
    if (m == 0){
        return Blm_ast(l,m,beta)/(2.0*l*(l+1)*pow(beta,l+1)*gammaLorentz(beta));
    } else {
        return Blm_ast(l,m,beta)/(l*(l+1)*pow(beta,l+1)*gammaLorentz(beta));
    }
}

double Wlm_ast(int l, int m, double beta){
    if (m==0){
        return m*Alm_ast(l,m,beta)/(l*(l+1)*pow(beta,l));
    } else {
        return 2.0*m*Alm_ast(l,m,beta)/(l*(l+1)*pow(beta,l));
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

//  Para el cálculo del comportamiento de los coeficientes de Mie para bajo contraste

//  Segunda derivada de la función j_l
complex<double> SD_RB_J(int l, complex<double> z){
    return -2.0*(double(l)*sph_besselJ(l-1,z)/double(2*l+1)-double(l+1)*sph_besselJ(l+1,z)/double(2*l+1))/z + (double(l*(l+1))/(z*z)-1.0)*sph_besselJ(l,z);
}
//  Segunda derivada de la función psi_l
complex<double> SD_RB_psi(int l, complex<double> z){
    return z*SD_RB_J(l,z) + 2.0*(double(l)*sph_besselJ(l-1,z)/double(2*l+1)-double(l+1)*sph_besselJ(l+1,z)/double(2*l+1));
}


//---------- DEFINICIÓN DE LOS COEFICIENTES DE MIE ----------

//  Coeficiente de multipolos eléctricos
complex<double> tlE(int l, double hbaromega, double a){
    return -1.*(RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))-N_Drude(hbaromega)*RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))-N_Drude(hbaromega)*RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}
//  Coeficiente de multipolos magnéticos
complex<double> tlM(int l, double hbaromega, double a){
    return -1.*(N_Drude(hbaromega)*RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (N_Drude(hbaromega)*RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_Drude(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}

//  NOTA: Las siguientes cuatro funciones fueron agregadas el 9 de junio de 2025 a raíz de la discusión 
//  de las resonancias morfológicas con A. Reyes Coronado, W. L. Mochán Backal y R. G. Barrera y Pérez

//  Coeficiente de multipolos eléctricos para altas energías
complex<double> tlEaltas(int l, double hbaromega, double a){
    return (RB_psi(l,x_tam(hbaromega,a))*(-1.0*D_RB_psi(l,x_tam(hbaromega,a)) + x_tam(hbaromega,a)*SD_RB_psi(l,x_tam(hbaromega,a)))-x_tam(hbaromega,a)*D_RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))*(1.0-N_Drude(hbaromega));
}
//  Coeficiente de multipolos magnéticos para altas energías
complex<double> tlMaltas(int l, double hbaromega, double a){
    return (RB_psi(l,x_tam(hbaromega,a))*(D_RB_psi(l,x_tam(hbaromega,a)) + x_tam(hbaromega,a)*SD_RB_psi(l,x_tam(hbaromega,a)))-x_tam(hbaromega,a)*D_RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))*(1.0-N_Drude(hbaromega));
}
//  Coeficiente de multipolos eléctricos sin resonancias dependientes de la morfología
complex<double> tlEbajas(int l, double hbaromega, double a){
    return tlE(l,hbaromega,a)*(1.0-erf(0.5*(hbaromega-15.0)))/2.0; //Los parámetros de la función Erf que multiplica están ajustados para tener una transición "suave" de bajas a altas energías
}
//  Coeficiente de multipolos eléctricos sin resonancias dependientes de la morfología
complex<double> tlMbajas(int l, double hbaromega, double a){
    return tlM(l,hbaromega,a)*(1.0-erf(0.5*(hbaromega-15.0)))/2.0;
}

//--------- Modificación de la función de Bessel K para órdenes "grandes" y argumentos "pequeños"
double BesselK(int m, double z){
    if (m>15 && z < 1.5){
        return 0.5*factorial(m - 1)*pow(2.0/z,m)-0.5*factorial(m - 2)*pow(2.0/z,m-2);
    } else {
        return boost::math::cyl_bessel_k(m,z);
    }
}

//----------    DEFINICIÓN DE LAS FUNCIONES ESPECTRALES AUXILIARES SIMPLIFICADAS   ----------

//  Función espectral auxiliar simplificada eléctrica
complex<double> FEASelectrica(int l, int m, double a, double b, double beta, double hbaromega, double r){
    if(hbaromega > 0.000001){
        return i_m(m)*tlE(l,hbaromega,a)*BesselK(m,abs(hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(1i*hbaromega*r/hbarcluz);
    } else if (hbaromega < -0.000001) {
        return conj(i_m(m)*tlE(l,-1.*hbaromega,a)*BesselK(m,abs(-1.*hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(-1.*1i*hbaromega*r/hbarcluz));
    } else {
        return 0.0+0.0*1i;
    }
}
//  Función espectral auxiliar simplificada magnética
complex<double> FEASmagnetica(int l, int m, double a, double b, double beta, double hbaromega, double r){
    if(hbaromega> 0.000001){
        return i_m(m)*tlM(l,hbaromega,a)*BesselK(m,abs(hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(1i*hbaromega*r/hbarcluz);
    } else if (hbaromega < -0.000001) {
        return conj(i_m(m)*tlM(l,-1.*hbaromega,a)*BesselK(m,abs(-1.*hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(-1.*1i*hbaromega*r/hbarcluz));
    } else {
        return 0.0+0.0*1i;
    }
}

//  Función espectral auxiliar simplificada eléctrica con resonancias fabri-perot suprimidas
complex<double> FEASelectrica_bajas(int l, int m, double a, double b, double beta, double hbaromega, double r){
    if(hbaromega>=0){
        return i_m(m)*tlEbajas(l,hbaromega,a)*boost::math::cyl_bessel_k(m,abs(hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(1i*hbaromega*r/hbarcluz);
    } 
    else{
        return conj(i_m(m)*tlEbajas(l,-1.*hbaromega,a)*boost::math::cyl_bessel_k(m,abs(-1.*hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(-1.*1i*hbaromega*r/hbarcluz));
    }
}
//  Función espectral auxiliar simplificada magnética con resonancias fabri-perot suprimidas
complex<double> FEASmagnetica_bajas(int l, int m, double a, double b, double beta, double hbaromega, double r){
    if(hbaromega>=0){
        return i_m(m)*tlMbajas(l,hbaromega,a)*boost::math::cyl_bessel_k(m,abs(hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(1i*hbaromega*r/hbarcluz);
    } 
    else{
        return conj(i_m(m)*tlMbajas(l,-1.*hbaromega,a)*boost::math::cyl_bessel_k(m,abs(-1.*hbaromega)*b/(hbarcluz*beta*gammaLorentz(beta)))*exp(-1.*1i*hbaromega*r/hbarcluz));
    }
}



//----------    DEFINICIÓN DE LAS COMPONENTES DE LOS VECTORES DE SELECCIÓN  ----------

//  Función para calcular las componentes \vb{I}: interacciones homopolares
double I_comp(int l, int m, int mp) {
    if (mp == (m - 1)) {
        if ((m == 1) && (mp == 0)){
            return 0.;
        } else {
            return -1.*sqrt(double(l*(l + 1) - m*(m - 1))) / 4.0;
        }
    } else if (m == mp) {
        return  -1.*m/2. ;
    } else if (mp == (m + 1)) {
        if (m == 0){
            return -1.*sqrt(double(l*(l + 1))) / 2.0;
        } else {
            return -1.*sqrt(double(l*(l + 1) - m*(m + 1))) / 4.0;
        }
    } else {
        return 0.0; // Caso en que no cumple ninguna condición
    }
}

//  Función para calcular las componentes de \vb{Pi}: interacciones heteropolares
double Pi_comp(int l, int m, int mp) {
    if (mp == (m - 1)) {
        if ((m == 1) && (mp == 0)){
            return -1.*double(l*l-1)*sqrt(double((l + 1)*l)/double((2*l + 1)*(2*l - 1))) / 2.;
        } else {
            return -1.*double(l*l-1)*sqrt(double((l + m)*(l + m - 1))/double((2*l + 1)*(2*l - 1))) / 4.;
        }
    } else if (m == mp) {
        if (m == 0){
            return double(l*l-1)*sqrt(double(l*l)/double((2*l + 1)*(2*l - 1)));
        } else {
            return double(l*l-1)*sqrt(double((l - m)*(l + m))/double((2*l + 1)*(2*l - 1))) / 2. ;
        }
    } else if (mp == (m + 1)) {
        if (m == 0){
            return double(l*l-1)*sqrt(double((l)*(l - 1))/double((2*l + 1)*(2*l - 1))) / 2.;
        } else {
            return double(l*l-1)*sqrt(double((l - m)*(l - m - 1))/double((2*l + 1)*(2*l - 1))) / 4.;
        }
    } else {
        return 0.0; // Caso en que no cumple ninguna condición
    }
}

int main() {

    inicializar_III();                  //  Inicializa la lista de Coeficientes I^{l,m}_{j,l-j} calculada por J. Castrejón

    int l_max;                          //  Orden de la función espectral auxiliar simplificada
    double a, b, beta;                  //  Parámetros variables del problema
    const double r = 0;            //  Radio de integración de la superficie: se escoge c/2 para que el pulso generado se centre en t=0.5 fs
    int contador=0;

    int N;                           //  Potencia de 2 para generar el número de datos
    double T;                           //  El dominio temporal será [-T,T]
    const double tolerancia = 1e-12;    //  Umbral para reemplazar valores pequeños por cero
    double hbaromega_min, hbaromega_max;               //  Intervalo de tiempo para acotar el número de datos en Mathematica y pueda procesarlos

    char opcion;
    char resultado;

    do {// Obtener los parámetros físicos del sistema
        cout << "Introduce el valor mínimo del intervalo de energía [eV]: ";
        cin >> hbaromega_min;
        cout << "Introduce el valor máximo del intervalo de energía [eV]: ";
        cin >> hbaromega_max;
        cout << "Introduce el número de datos para la partición homogénea del dominio: ";
        cin >> N;

        // Calcular la cantidad
        double delta_omega = (hbaromega_max-hbaromega_min)/(hbar*N);
        cout << "El dominio espectral será [" << hbaromega_min << "," << hbaromega_max << "] eV" << " con pasos de " << hbar*delta_omega << " eV" << endl;

        // Preguntar al usuario si desea continuar o reiniciar
        cout << "¿Quieres ejecutar el resto del programa (e) o volver a introducir n y T (r)? (e/r): ";
        cin >> opcion;

        // Validar la entrada del usuario
        while (opcion != 'e' && opcion != 'r') {
            std::cout << "Opción inválida. Por favor elige 'e' para ejecutar o 'r' para reiniciar: ";
            std::cin >> opcion;
        }

    } while (opcion == 'r');

    // Obtener los parámetros físicos del sistema
    cout << "Introduce orden multipolar máximo: ";
    cin >> l_max;
    cout << "Introduce el valor del radio a [nm]: ";
    cin >> a;
    cout << "Introduce el valor del parámetro de impacto b [nm]: ";
    cin >> b;
    cout << "Introduce el valor de la rapidez relativa del electrón beta (0<beta<1): ";
    cin >> beta;

    auto start = chrono::high_resolution_clock::now();  //  Inicia el cronómetro de ejecución de cálculos

    // Declaración de las FEAS como vectores de vectores en ambos domninios 
    vector<vector<vector<complex<double>>>> OmegaE_matriz_in_freq_domain(l_max + 1); 
    vector<vector<vector<complex<double>>>> OmegaM_matriz_in_freq_domain(l_max + 1);

    // Inicialización de los vectores para cada valor de l y m.
    vector<double> freq_domain_values(N);
    for (int l = 1; l <= l_max; l++) {
        OmegaE_matriz_in_freq_domain[l].resize(l + 2);
        OmegaM_matriz_in_freq_domain[l].resize(l + 2);
        for (int m = 0; m <= l; m++) {
            OmegaE_matriz_in_freq_domain[l][m].resize(N, 0.0); // Inicialización con ceros
            OmegaM_matriz_in_freq_domain[l][m].resize(N, 0.0);
        }
    }

    double delta_omega = (hbaromega_max-hbaromega_min)/(hbar*N);
    for(int l = 1; l <= l_max; l++){
        for(int m = 0; m <= l; m++){
            //----------    Calcular los valores de las FEAS en frecuencias
            #pragma omp parallel for
            for(int j = 0; j < N; j++) {
                double omega = (hbaromega_min/hbar) + j*delta_omega + numeric_limits<double>::epsilon();
                freq_domain_values[j] = hbar*omega;
                OmegaE_matriz_in_freq_domain[l][m][j] = FEASelectrica(l, m, a, b, beta, hbar*omega, r);         // Para considerar sólo las contribuciones de bajas frecuencias, agregar "_bajas" a "FEASelectrica"
                if (m!=0){
                    OmegaM_matriz_in_freq_domain[l][m][j] = FEASmagnetica(l, m, a, b, beta, hbar*omega, r);     // Para considerar sólo las contribuciones de bajas frecuencias, agregar "_bajas" a "FEASmagnetica"
                }
            }
       }
    }
     
    // Calcular las componentes de la fuerza de retroceso en aproximación dipolar
    vector<double> RLMED_homo_X(N);
    vector<double> RLMED_hetero_Elec_X(N);
    vector<double> RLMED_hetero_Magn_X(N);
    vector<double> RLMED_total_X(N);
    
    vector<double> RLMED_homo_Z(N);
    vector<double> RLMED_hetero_Elec_Z(N);
    vector<double> RLMED_hetero_Magn_Z(N);
    vector<double> RLMED_total_Z(N);
    
    #pragma omp parallel for /*(se acorta el tiempo a la mitad pero la workstation empieza a sonar mucho)*/
    for (int j = 0; j < N ; j++){
        for (int l = 1; l <= l_max; l++){
            for (int m = 0; m <= l; m++){
                if (m == 0){
                    RLMED_homo_X[j] +=  -(-1.0*Vlm_ast(l,0,beta)*Wlm_ast(l,1,beta)*real(OmegaE_matriz_in_freq_domain[l][0][j]*conj(OmegaM_matriz_in_freq_domain[l][1][j])) + 
                                                  Vlm_ast(l,1,beta)*Wlm_ast(l,0,beta)*real(OmegaE_matriz_in_freq_domain[l][1][j]*conj(OmegaM_matriz_in_freq_domain[l][0][j])))*I_comp(l,0,1);
                } else if (m == l){
                    RLMED_homo_X[j] +=  -pow(-1.0,m)*(-1.0*Vlm_ast(l,l,beta)*Wlm_ast(l,l-1,beta)*real(OmegaE_matriz_in_freq_domain[l][l][j]*conj(OmegaM_matriz_in_freq_domain[l][l-1][j])) + 
                                                              Vlm_ast(l,l-1,beta)*Wlm_ast(l,l,beta)*real(OmegaE_matriz_in_freq_domain[l][l-1][j]*conj(OmegaM_matriz_in_freq_domain[l][l][j])))*I_comp(l,l,l-1);
                } else {
                    RLMED_homo_X[j] +=  -pow(-1.0,m)*((-1.0*Vlm_ast(l,m,beta)*Wlm_ast(l,m-1,beta)*real(OmegaE_matriz_in_freq_domain[l][m][j]*conj(OmegaM_matriz_in_freq_domain[l][m-1][j])) + 
                                                               Vlm_ast(l,m-1,beta)*Wlm_ast(l,m,beta)*real(OmegaE_matriz_in_freq_domain[l][m-1][j]*conj(OmegaM_matriz_in_freq_domain[l][m][j])))*I_comp(l,m,m-1) +
                                                         (-1.0*Vlm_ast(l,m,beta)*Wlm_ast(l,m+1,beta)*real(OmegaE_matriz_in_freq_domain[l][m][j]*conj(OmegaM_matriz_in_freq_domain[l][m+1][j])) + 
                                                               Vlm_ast(l,m+1,beta)*Wlm_ast(l,m,beta)*real(OmegaE_matriz_in_freq_domain[l][m+1][j]*conj(OmegaM_matriz_in_freq_domain[l][m][j])))*I_comp(l,m,m+1));  //Componente transversal fuerza homopolar
                }
                if (l == 1){
                    RLMED_hetero_Elec_X[j] += 0.0;
                    RLMED_hetero_Magn_X[j] += 0.0;
                } else {
                    if (m == 0){
                        RLMED_hetero_Elec_X[j] += +2.0*(Vlm_ast(l,0,beta)*Vlm_ast(l-1,1,beta)*real(OmegaE_matriz_in_freq_domain[l][0][j]*conj(OmegaE_matriz_in_freq_domain[l-1][1][j])))*Pi_comp(l,0,1);
                        RLMED_hetero_Magn_X[j] += -2.0*(Wlm_ast(l,0,beta)*Wlm_ast(l-1,1,beta)*real(OmegaM_matriz_in_freq_domain[l][0][j]*conj(OmegaM_matriz_in_freq_domain[l-1][1][j])))*Pi_comp(l,0,1);
                    } else if (m >= (l-1)){
                        RLMED_hetero_Elec_X[j] += +2.0*(Vlm_ast(l,m,beta)*Vlm_ast(l-1,m-1,beta)*real(OmegaE_matriz_in_freq_domain[l][m][j]*conj(OmegaE_matriz_in_freq_domain[l-1][m-1][j])))*Pi_comp(l,m,m-1);
                        RLMED_hetero_Magn_X[j] += -2.0*(Wlm_ast(l,m,beta)*Wlm_ast(l-1,m-1,beta)*real(OmegaM_matriz_in_freq_domain[l][m][j]*conj(OmegaM_matriz_in_freq_domain[l-1][m-1][j])))*Pi_comp(l,m,m-1);
                    } else {
                        RLMED_hetero_Elec_X[j] += +2.0*((Vlm_ast(l,m,beta)*Vlm_ast(l-1,m-1,beta)*real(OmegaE_matriz_in_freq_domain[l][m][j]*conj(OmegaE_matriz_in_freq_domain[l-1][m-1][j])))*Pi_comp(l,m,m-1) +
                                                        (Vlm_ast(l,m,beta)*Vlm_ast(l-1,m+1,beta)*real(OmegaE_matriz_in_freq_domain[l][m][j]*conj(OmegaE_matriz_in_freq_domain[l-1][m+1][j])))*Pi_comp(l,m,m+1));  //Componente transversal fuerza heteropolar
                        RLMED_hetero_Magn_X[j] += -2.0*((Wlm_ast(l,m,beta)*Wlm_ast(l-1,m-1,beta)*real(OmegaM_matriz_in_freq_domain[l][m][j]*conj(OmegaM_matriz_in_freq_domain[l-1][m-1][j])))*Pi_comp(l,m,m-1) +
                                                        (Wlm_ast(l,m,beta)*Wlm_ast(l-1,m+1,beta)*real(OmegaM_matriz_in_freq_domain[l][m][j]*conj(OmegaM_matriz_in_freq_domain[l-1][m+1][j])))*Pi_comp(l,m,m+1));
                    }
                }
                RLMED_homo_Z[j] += -2.0*pow(-1.0,m)*Vlm_ast(l,m,beta)*Wlm_ast(l,m,beta)*real(OmegaE_matriz_in_freq_domain[l][m][j]*conj(OmegaM_matriz_in_freq_domain[l][m][j]))*I_comp(l,m,m);                                                                                                                                                    //Componente transversal fuerza homopolar
                if ((l == 1) || (m > (l-1))){
                    RLMED_hetero_Elec_Z[j] += 0.0;
                    RLMED_hetero_Magn_Z[j] += 0.0;
                } else {
                    RLMED_hetero_Elec_Z[j] += +2.0*(Vlm_ast(l,m,beta)*Vlm_ast(l-1,m,beta)*real(OmegaE_matriz_in_freq_domain[l][m][j]*conj(OmegaE_matriz_in_freq_domain[l-1][m][j])))*Pi_comp(l,m,m);              //Componente transversal fuerza heteropolar
                    RLMED_hetero_Magn_Z[j] += +2.0*(Wlm_ast(l,m,beta)*Wlm_ast(l-1,m,beta)*real(OmegaM_matriz_in_freq_domain[l][m][j]*conj(OmegaM_matriz_in_freq_domain[l-1][m][j])))*Pi_comp(l,m,m);
                }
            }
        }
        RLMED_total_X[j]  = RLMED_homo_X[j] + RLMED_hetero_Elec_X[j] + RLMED_hetero_Magn_X[j];
        RLMED_total_Z[j]  = RLMED_homo_Z[j] + RLMED_hetero_Elec_Z[j] + RLMED_hetero_Magn_Z[j];    
    }

    auto stop = chrono::high_resolution_clock::now();   //  Para el cronómetro de ejecución de cálculos
    auto duration = chrono::duration_cast<chrono::microseconds>(stop - start)/(60*pow(10.,6.));

    // Obtén la ruta del directorio actual
    filesystem::path currentPath = filesystem::current_path();

    // Define el nombre de la subcarpeta
    string subfolderName = "RLMED for Al";

    // Crea la ruta de la subcarpeta dentro del directorio actual
    std::filesystem::path folderPath = currentPath / subfolderName;// Define la ruta de la carpeta donde quieres guardar los archivos

    // Asegúrate de que la carpeta existe (si no, la crea automáticamente)
    if (!std::filesystem::exists(folderPath)) {
        std::filesystem::create_directory(folderPath);
        std::cout << "Carpeta creada: " << folderPath << std::endl;
    }

    // Usa un std::ostringstream para construir el nombre del archivo con formato adecuado
    ostringstream nombre_archivo;
    nombre_archivo  <<  "RLMED_Al_a" << fixed << setprecision(1) << a 
                    <<  "_b"    << fixed << setprecision(1) << b
                    << "_beta"  << fixed << setprecision(2) << beta
                    << "_lmax"  << l_max << ".txt";

    // Define el nombre y la ruta completa del archivo .txt
    filesystem::path filePath= folderPath / nombre_archivo.str();

    // Abrir el archivo .txt para escribir
    std::ofstream archivo(filePath);
        archivo << "a="         << a << " nm" << "\t"
                << "b="         << b << " nm" << "\t"
                << "beta="      << beta << "\t"
                << "l_max="     << l_max << "\t"
                << "t_computo=" << duration.count() << " min" << "\n";
        archivo << "hbaromega [eV]" << "\t" << "P_x^tot" << "\t" << "P_z^tot" << "\t" << "P_x^homo" << "\t" << "P_z_^homo" << "\t" << "P_x_^hetero,E" << "\t" << "P_z_^hetero,E" << "\t" << "P_x_^hetero,M" << "\t" << "P_z_^hetero,M" << "\n";
    for (int i = 0; i < N; i++) {
        archivo << freq_domain_values[i]    << "\t" << RLMED_total_X[i]       << "\t" << RLMED_total_Z[i] 
                                            << "\t" << RLMED_homo_X[i]        << "\t" << RLMED_homo_Z[i] 
                                            << "\t" << RLMED_hetero_Elec_X[i] << "\t" << RLMED_hetero_Elec_Z[i]
                                            << "\t" << RLMED_hetero_Magn_X[i] << "\t" << RLMED_hetero_Magn_Z[i] << "\n";
    }
    archivo.close();

    cout << "Lo resultados fueron guardados en " << nombre_archivo.str() << endl;
    cout << "Tiempo de cómputo: " << duration.count() << " minutos" << endl;

    return 0;
}