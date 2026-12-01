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
//              g++ -o Coeficientes_Mie_Si.out Coeficientes_Mie_Si.cpp Faddeeva.cc -lm -lcomplex_bessel -fopenmp
//          Para ejecutar:
//              ./Coeficientes_Mie_Si.out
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
double hbargamma    = 0.197;                                //  Dammping por la constante de Planck: 0.197 eV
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
        return 1.0  +   JiBB(10, 8.005e-2, 1.0e-3, 3.468, 1.265e-1, hbaromega) +
                        JiBB(10, 2.057e-1, 1.0e-3, 4.258, 1.702e-1, hbaromega) +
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
    return -1.*(RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-N_BB_Si(hbaromega)*RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-N_BB_Si(hbaromega)*RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}
//  Coeficiente de multipolos magnéticos
complex<double> tlM(int l, double hbaromega, double a){
    return -1.*(N_BB_Si(hbaromega)*RB_psi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_psi(l,x_tam(hbaromega,a)))/
    (N_BB_Si(hbaromega)*RB_xi(l,x_tam(hbaromega,a))*D_RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))-RB_psi(l,N_BB_Si(hbaromega)*x_tam(hbaromega,a))*D_RB_xi(l,x_tam(hbaromega,a)));
}

//  Coeficiente de multipolos eléctricos sin resonancias dependientes de la morfología
complex<double> tlEbajas(int l, double hbaromega, double a){
    return tlE(l,hbaromega,a)*(1.0-erf(0.5*(hbaromega-18.0)))/2.0; //Los parámetros de la función Erf que multiplica están ajustados para tener una transición "suave" de bajas a altas energías
}
//  Coeficiente de multipolos eléctricos sin resonancias dependientes de la morfología
complex<double> tlMbajas(int l, double hbaromega, double a){
    return tlM(l,hbaromega,a)*(1.0-erf(0.5*(hbaromega-18.0)))/2.0;
}


int main() {

    int l_max;                          //  Orden de la función espectral auxiliar simplificada
    double a;                  //  Parámetros variables del problema

    int N;                           //  Potencia de 2 para generar el número de datos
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
    cout << "Introduce orden multipolar: ";
    cin >> l_max;
    cout << "Introduce el valor del radio a [nm]: ";
    cin >> a;

    auto start = chrono::high_resolution_clock::now();  //  Inicia el cronómetro de ejecución de cálculos

    // Declaración de las FEAS como vectores de vectores en ambos domninios 
    vector<double> freq_domain_values(N);
    vector<complex<double>> Coeficiente_electrico(N); 
    vector<complex<double>> Coeficiente_magnetico(N);
    vector<complex<double>> FuncionDielectrica(N);

    double delta_omega = (hbaromega_max-hbaromega_min)/(hbar*N);
            #pragma omp parallel for
            for(int j = 0; j < N; j++) {
                double omega = (hbaromega_min/hbar) + j*delta_omega + numeric_limits<double>::epsilon();
                freq_domain_values[j] = hbar*omega;
                Coeficiente_electrico[j] = tlE(l_max, hbar*omega, a);         // Para considerar sólo las contribuciones de bajas frecuencias, agregar "_bajas" a "FEASelectrica"
                Coeficiente_magnetico[j] = tlM(l_max, hbar*omega, a);     // Para considerar sólo las contribuciones de bajas frecuencias, agregar "_bajas" a "FEASmagnetica"
                FuncionDielectrica[j] = epsilon_BB_Si(hbar*omega);
            }

    auto stop = chrono::high_resolution_clock::now();   //  Para el cronómetro de ejecución de cálculos
    auto duration = chrono::duration_cast<chrono::microseconds>(stop - start)/(60*pow(10.,6.));

    // Obtén la ruta del directorio actual
    filesystem::path currentPath = filesystem::current_path();

    // Define el nombre de la subcarpeta
    string subfolderName = "Coeficientes de Mie para Si";

    // Crea la ruta de la subcarpeta dentro del directorio actual
    std::filesystem::path folderPath = currentPath / subfolderName;// Define la ruta de la carpeta donde quieres guardar los archivos

    // Asegúrate de que la carpeta existe (si no, la crea automáticamente)
    if (!std::filesystem::exists(folderPath)) {
        std::filesystem::create_directory(folderPath);
        std::cout << "Carpeta creada: " << folderPath << std::endl;
    }

    // Usa un std::ostringstream para construir el nombre del archivo con formato adecuado
    ostringstream nombre_archivo;
    nombre_archivo  <<  "Coeficientes_Si_a" << fixed << setprecision(1) << a 
                    << "_l"  << l_max << ".txt";

    // Define el nombre y la ruta completa del archivo .txt
    filesystem::path filePath= folderPath / nombre_archivo.str();

    // Abrir el archivo .txt para escribir
    std::ofstream archivo(filePath);
        archivo << "a="         << a << " nm" << "\t"
                << "l_max="     << l_max << "\t"
                << "t_computo=" << duration.count() << " min" << "\n";
        archivo << "hbaromega [eV]" << "\t" << "Re{t_l^E}" << "\t" << "Im{t_l^E}" << "\t" << "Re{t_l^M}" << "\t" << "Im{t_l^M}" << "\t" << "Re{eps}" << "\t" << "Im{eps}" << "\n";
    for (int i = 0; i < N; i++) {
        archivo << freq_domain_values[i]    << "\t" << Coeficiente_electrico[i].real()  << "\t" << Coeficiente_electrico[i].imag() 
                                            << "\t" << Coeficiente_magnetico[i].real()  << "\t" << Coeficiente_magnetico[i].imag()
                                            << "\t" << FuncionDielectrica[i].real()     << "\t" <<  FuncionDielectrica[i].imag()    << "\n";
    }
    archivo.close();

    cout << "Lo resultados fueron guardados en " << nombre_archivo.str() << endl;
    cout << "Tiempo de cómputo: " << duration.count() << " minutos" << endl;

    return 0;
}