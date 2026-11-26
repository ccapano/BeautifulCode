------ Repository with fun mathematical models showcasing the beauty in mathematics -------

Author: Carlo Filippo Capano 
Mechanical and Process Engineering ETH Zurich 
Caltech Gharib Research Group 

----- 3Body_Problem ------
Simulates the normalized gravitational force of three unitary masses.
Initial positions and velocities of each are randomly determined at startup setting the barycenter at the origin. 
The aggregate momentum of the system is removed to ensure the barycenter remains at the origin

G = 1
m = 1 

Can of course code different mass, add more object, etc

2 coded validation scenarios - 2 body circular orbit, and the stable figure 8 3body trajectory. 


----- Logistic Equation ------
Propagates the logistic equation and records the final values of the trajectory. These are then plotted against the famous r parameter to create the famous bifurcation diagram that introduces chaos to the world


----- Sierpinski Triangle ------ 
Incredibly simple vector addition rules within a triangle create a beautiful fractal. I challenged myself to create the code entirely without any external help from the internet or AI - the result is the Chaos_Triangle.py script that is successful in doing sequential computation to populate the triangle. This means each coordinate is found sequentially one after the other in the for loop. Then I asked GPT-6 astra to parallelize the computation using matrix multiplication and CUDA GPU, that is run through the run_parralel_chaos_triangle.sh bash file. This simple and quick project also provided insight into the power of GPU in computer graphics and matrix multiplication when attempting to result an image. Overall, was very fun to make. 

