function result = d_computation_fnc(theta)

global l1 lc1 w1 h1 m1 I1
global l2 lc2 w2 h2 m2 I2

    theta;
    cosq2 = cos(theta(2));
    
    D=zeros(2,2);
    D(1,1) = m1 * lc1^2 ...
           + m2 * (l1^2 + lc2^2 +2*l1*lc2*cosq2) ...
           + I1 ...
           + I2;
    D(1,2) = m2 * (lc2^2 + l1*lc2*cosq2) ...
           + I2;
    D(2,1) = D(1, 2);
    D(2,2) = m2 * lc2^2 ...
           + I2;

    result=D;
