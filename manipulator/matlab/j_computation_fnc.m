function result=j_computation_fnc(theta)


global l1 lc1 w1 h1 m1 I1
global l2 lc2 w2 h2 m2 I2

    cosq1 = cos(theta(1));
    cosq12 = cos(theta(1)+ theta(2));
    sinq1 = sin(theta(1));
    sinq12 = sin(theta(1)+ theta(2));

    J=zeros(2,2);
    J(1, 1) = -l1*sinq1 - l2*sinq12;
    J(1, 2) = -l2*sinq12;
    J(2, 1) =  l1*cosq1 + l2*cosq12;
    J(2, 2) =  l2*cosq12;
    



    result=J;
