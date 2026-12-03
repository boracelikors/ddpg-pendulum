function result=inverse_kinematics_fnc(p_input)

global l1 lc1 w1 h1 m1 I1
global l2 lc2 w2 h2 m2 I2

x_input=p_input(1);
y_input=p_input(2);

%D_variable=(x_input^2+y_input^2-l1^2-l2^2)/(2*l1*l2);
D_variable=(x_input^2+y_input^2-l1^2-l2^2)/(2*l1*l2)

if norm(D_variable) > 1

    %D_variable=D_variable/norm(D_variable);

    result=[555;555];

else

    theta2_output=atan2(sqrt(1-D_variable^2),D_variable);

    theta1_output=atan2(y_input,x_input) ...
                 -atan2(l2*sin(theta2_output),l1+l2*cos(theta2_output));

    result=[theta1_output;theta2_output];

end