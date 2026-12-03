clear all
close all


global step_time stop_time no_of_iterations


global l1 lc1 w1 h1 m1 I1
global l2 lc2 w2 h2 m2 I2
global g_c
global x_wall b_wall k_wall

global Kp Kd
global B




%simulation parameters
step_time = 0.001;
stop_time = 2;
no_of_iterations = floor(stop_time/step_time + 1);

% number of links
no_of_links = 2;

% link parameters
l1 = 0.5;
lc1 = 0.25;
w1 = 0.2;
h1 = 0.1;
m1 = 5;
I1 = (1/12)*m1*(l1^2+w1^2);


l2 = 0.4;
lc2 = 0.2;
w2 = 0.1;
h2 = 0.05;
m2 = 4;
I2 = (1/12)*m2*(l2^2+w2^2);

%gravity constant
g_c=9.81;


%inertia matrix
D=eye(2);

%centripatal and coriolis matrix
C=eye(2);

%friction matrix
B= [5.4 0; 0 5.1];

%wall parameters
x_wall = 1;
b_wall = 3000;
k_wall = 100000;


%controller parameters
 Kp = [8000 0 ; 0 5000]
 Kd = [200 0 ; 0 100];



%reference variables
q_ref = [1 ; 1];
q_ref_old =[1; 1];




% joint positions
q = [0 ; 0];


%joint velocities
q_dot = [0 ; 0];


%joint accelerations
q_dotdot = [0 ; 0];


%joint torques
tau = [0 ; 0];


%force reference
f_ref=10; %17 jul 2025


%simulation
pd_tester

%plots
result_plotter







 









