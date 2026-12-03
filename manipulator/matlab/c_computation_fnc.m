function result = c_computation_fnc(theta, theta_dot)

global l1 lc1 w1 h1 m1 I1
global l2 lc2 w2 h2 m2 I2


    sinq2 = sin(theta(2));
    h = -m2*l1*lc2*sinq2;

    C=zeros(2,2);
    C(1, 1) = h * theta_dot(2);
    C(1, 2) = h * (theta_dot(1)+theta_dot(2));
    C(2, 1) = -h * theta_dot(1);
    C(2, 2) = 0;
  
    



    result=C;