function result=g_computation_fnc(theta)


global l1 lc1 w1 h1 m1 I1
global l2 lc2 w2 h2 m2 I2
global g_c

    
    cosq1 = cos(theta(1));
    cosq12 = cos(theta(1)+ theta(2));

    g=zeros(2,1);
    g(1) = ( (m1*lc1 + m2 *l1)*cosq1 + m2*lc2*cosq12 )*g_c;
    g(2) = m2*lc2*cosq12*g_c;


    result=g;
