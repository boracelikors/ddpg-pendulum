function result=forward_kinematics_fnc(theta)

global l1 lc1 w1 h1 m1 I1
global l2 lc2 w2 h2 m2 I2

    cosq1 = cos(theta(1));
    cosq12 = cos(theta(1)+ theta(2));
    sinq1 = sin(theta(1));
    sinq12 = sin(theta(1)+ theta(2));

    p_vector =zeros(2,1);
    p_vector(1) = l1 * cosq1 + l2 * cosq12;
    p_vector(2) = l1 * sinq1 + l2 * sinq12;

    result=p_vector;





