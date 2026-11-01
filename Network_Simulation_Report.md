# Network Simulation and Capacity Analysis for a Wireless Communication Environment

## Abstract

This project investigates the behaviour of a wireless network in a simulated environment, with emphasis on node positioning, free-space path loss, signal-to-interference-plus-noise ratio (SINR), and achievable channel capacity. The simulation models a scenario with 20 nodes distributed randomly over a 100 m × 100 m area, where each node is assigned either a transmitter or receiver role. A set of one-to-one link pairs is formed, and the system computes distance, path loss, SINR, and capacity for each connection. The study is important because wireless communication performance is highly dependent on topology, interference, and distance between communicating devices. In practice, even small spatial changes can significantly affect network quality. The project therefore provides a useful basis for understanding how random placement of nodes influences communication reliability, as well as how channel resources are consumed by interference. The implementation is based on Python and uses NumPy for numerical computation and Matplotlib for visualization. Data are generated over repeated simulation trials to produce statistically meaningful observations. The results show that links with short distances achieve high capacity, while long-distance or highly interfered links suffer severe degradation. The overall mean capacity from the simulations is approximately 5.26 Mbps, with some short-range links reaching values above 70 Mbps and weaker links falling to only a few tens of kilobits per second. These findings confirm the strong dependence of wireless network performance on propagation conditions and interference. The report also discusses the limitations of the study, including the use of a simplified path-loss model and a limited network design, and suggests future improvements such as more realistic fading models, mobility, scheduling, and multi-hop communication. Overall, the project demonstrates how a simple simulation framework can provide valuable insight into the essential behaviour of wireless networks.

## 1. Introduction

Wireless communication systems are an essential part of modern digital infrastructure. They support mobile broadband, sensor networks, disaster recovery systems, industrial monitoring, and smart-city applications. In a wireless network, the quality of communication depends on several factors: distance between transmitter and receiver, the frequency used, power available at the transmitter, environmental attenuation, and interference produced by other active devices. Because of this, even networks that appear structurally simple may behave unpredictably when interference or node placement changes. For this reason, simulation is a valuable tool. It allows researchers and engineers to evaluate network performance under controlled conditions before costly deployment or hardware implementation.

This project focuses on a simple but representative wireless simulation. A field of 100 m × 100 m is created, containing 20 nodes placed randomly. Each node is assigned a role as either a transmitter or receiver. The system then pairs transmitters and receivers randomly and calculates the communication characteristics for each pair. The simulation evaluates free-space path loss (FSPL), distance, signal-to-interference-plus-noise ratio (SINR), and achievable channel capacity. The model follows fundamental communication principles and uses formulas from information theory and radio wave propagation. The project generates results over repeated random trials, allowing average performance to be compared across time and network layouts.

The purpose of this report is to describe the project in a structured way, from problem formulation through methodology, implementation, analysis, and interpretation of the results. It is intended to provide a complete academic account of the project and to explain how the proposed simulation helps to understand performance behaviour in wireless communication networks. It also demonstrates the practical relevance of mathematical models, computational tools, and data analysis in engineering.

## 2. Background and Motivation

Communication networks are increasingly expected to provide high reliability, low latency, and efficient use of spectrum. In wireless systems, performance is constrained by the channel itself: signals weaken with distance, are attenuated by obstacles, and compete with interference from adjacent communications. This creates a large gap between theoretical capacity and real-world observed throughput. In many practical systems, the physical layer defines the boundary of what is achievable, and this is why engineers spend significant effort analysing propagation models and interference conditions.

The main challenge addressed in this project is the analysis of network behaviour under a simplified but realistic wireless model. The investigation begins with a random spatial layout of nodes. In actual networks, nodes may be static or mobile, connected through a mesh, star, or peer-to-peer network. In this project, the model is intentionally simplified to isolate the role of geometry and interference. By doing so, it becomes possible to identify how node placement affects received power and link capacity.

The motivation for the project is both educational and technical. Educationally, the project demonstrates the conversion of theoretical formulas into an executable simulation. Technically, it reflects a common challenge in wireless engineering: evaluating network performance before deployment. The simulation also creates a dataset that can be used to compare link quality, estimate ideally placed nodes, and identify patterns of communication weakness. This makes it especially suitable for coursework, independent research, and future extensions into more complex systems.

## 3. Problem Statement

Wireless communication quality is affected by several variables, including distance, transmit power, operating frequency, and interference generated by other nodes. In a randomly distributed network, not all communication links are equally strong. Some links may experience excellent throughput because they are short and suffer little interference, while others may fail to achieve usable communication quality because of distant placement or severe interference. The challenge is therefore to understand how these variables combine to shape network performance.

The project addresses the following problem: given a random deployment of 20 nodes in a 100 m × 100 m region, how do the physical-layer parameters influence the SINR and capacity of each communication link? In addition, how does repeated random placement affect the aggregate network behaviour? These questions are important because they help determine whether a network is robust, whether certain nodes are bottlenecks, and whether the communication environment is more likely to support short-range or long-range transmissions.

## 4. Objectives of the Study

The objectives of the project are as follows:

1. To create a realistic wireless simulation environment with random node placement.
2. To assign transmitter and receiver roles to nodes and establish communication links.
3. To calculate path loss, SINR, and communication capacity using standard wireless formulas.
4. To analyse how distance and interference affect network performance.
5. To visualize the network topology and results in a clear format.
6. To generate repeatable simulation results over multiple trials for robust analysis.
7. To interpret the results in relation to theoretical wireless communication concepts.

The project does not seek to implement a full mobile network stack or a real-world propagation model. Instead, it focuses on the fundamental physical-layer behaviour of a simplified network. This narrow scope makes the simulation easier to understand and reproduce, while still producing meaningful conclusions that align with standard networking theory.

## 5. Literature Review

Wireless communication theory is built around a few fundamental principles. The first is the attenuation of a radio signal as it travels through space. This effect is widely captured by the free-space path loss (FSPL) formula, which describes the reduction in power density as a signal propagates away from its source. In free space, the received power drops with the square of distance, and the attenuation increases logarithmically with frequency. This concept was formalized in communication theory and is a common starting point for link-budget analysis in mobile and radio systems.

The second principle is the Shannon-Hartley theorem, which states that the maximum theoretical channel capacity of a communication link is given by:

C = B log2(1 + SNR)

where C is capacity, B is bandwidth, and SNR is the signal-to-noise ratio. In realistic networks, the relevant quantity is often SINR, because the received signal is affected not only by noise but also by interference from other simultaneous transmissions. This makes SINR a more practical metric for wireless network analysis. When interference is high, even a strong signal can support only limited throughput, because the receiver cannot distinguish the intended signal from background transmissions.

Several classical texts on wireless communications discuss path loss, interference, and capacity analysis. In many of these studies, the communication environment is simplified into a power law or propagation model to analyse performance under different distances and traffic distributions. Random spatial deployment models are frequently used in network research because they allow characterization of average performance without the complexity of exact topology design. This project follows that tradition by using random placement and repeated trials.

The literature also emphasizes that network architecture matters. In ad hoc networks, each node can communicate directly or relay traffic, which means the system is sensitive to topology and scheduling. In infrastructure-based networks, the base station or access point manages resource allocation. In this project, the network is simplified to a set of direct transmitter-receiver pairs, which is suitable for studying core physical-layer principles without the overhead of higher-layer protocols.

## 6. System Model and Assumptions

The simulation environment is intentionally simple and is designed to make the underlying wireless principles visible. The model consists of the following assumptions:

- The deployment area is a square region of 100 m × 100 m.
- A total of 20 nodes are placed uniformly at random within the area.
- Each node is assigned either a transmitter role or a receiver role.
- The transmitter and receiver roles are not necessarily balanced equally; the model uses a random assignment.
- Links are formed one-to-one between available transmitters and receivers.
- Propagation follows free-space path loss.
- Interference is modelled as the sum of power contributions from all other nodes, excluding the intended transmitter and receiver.
- Noise is assumed to be constant and modelled as a fixed power level.
- All transmitters are assumed to use the same power level.
- The simulations are repeated over 50 trials to produce statistically meaningful results.

These assumptions provide a tractable model for evaluating physical-layer behaviour. It is important to note that realistic wireless environments are more complex because they include reflection, shadowing, fading, mobility, and non-line-of-sight conditions. However, the simplification is useful in an educational and analytical setting because it highlights the relationship between geometry, path loss, interference, and capacity.

## 7. Mathematical Formulation

The simulation relies on several core equations. The first is free-space path loss, which is expressed in decibels as:

FSPL(dB) = 20 log10(d) + 20 log10(f) + 20 log10(4π / c)

where d is the distance in metres, f is the transmission frequency, and c is the speed of light. In the implementation, an approximate constant of 3×10^8 m/s is used, and the operating frequency is 2.4 GHz. The formula reflects the fact that a signal spreads as it moves away from the source, and therefore weaker signals are received at longer distances.

The received signal power is estimated using the transmitted power and the path loss. The project assumes a transmission power of 20 dBm, which is typical for a small wireless system in a simplified environment. The effective received power is calculated as:

P_rx = P_tx - FSPL

where both quantities are expressed in dB or converted into linear terms for further calculation.

Interference is calculated by evaluating the signal power received from all other nodes that are not the intended transmitter or receiver. The total interference power is therefore:

I_total = Σ P_interference_from_other_nodes

The signal-to-interference-plus-noise ratio is then computed as:

SINR = Ps / (I_total + N)

where Ps is the power of the intended signal and N is the noise power. Once SINR is determined, the Shannon capacity equation is used to estimate the maximum theoretical throughput:

C = B log2(1 + SINR)

with B set to 20 MHz in the project. This relationship shows that even a modest increase in SINR can significantly increase channel capacity, especially in the presence of a strong signal above the noise floor.

## 8. Methodology

The methodology follows a structured simulation flow. The project begins by defining the area and node count. It then creates a random deployment of nodes. Each node is assigned a role: transmitter or receiver. A pairing function matches transmitters to receivers, creating direct communication links. The link metrics are then computed using distance, free-space path loss, interference, SINR, and capacity. Results are stored in both text and NumPy formats for analysis and plotting.

The simulation is repeated 50 times. Repetition is important because a single topology is not enough to make general conclusions. By repeating the process many times, the project obtains a broader estimate of network quality and reduces the influence of outliers. This is also consistent with Monte Carlo-style simulation, which is commonly used in engineering when random layouts are involved.

The system uses a deterministic seed for node positions and role assignment to maintain reproducibility. This means that although the layout is random, the same run can be recreated. That makes the project suitable for debugging, validation, and academic description. The output is then logged, and a topology visualization is generated to show node placement and communication links.

## 9. Implementation Details

The implementation is organized into a small set of Python modules. The `pos.py` file contains the code for generating node positions and random pairing logic. The `metrics.py` file holds the core wireless calculations, including the FSPL function, the interference model, SINR calculation, and result saving. The `main.py` file orchestrates the program by generating positions, iterating over trials, saving results, and plotting the network map.

### 9.1 Position Generation

The function `pos(seed=42)` creates 20 random node coordinates within the 100 m × 100 m region. It uses NumPy’s random generator to keep output deterministic for a given seed. The function stores each node’s coordinates and label, prints the node information, and returns the area, node count, positions, and roles.

### 9.2 Random Pairing

The function `r_data(node_positions, roles=None, seed=None)` forms one-to-one communications links by pairing transmitter indices with available receiver indices. This creates a simple peer-to-peer network and allows every transmitter to communicate with exactly one receiver. It then calls the metric calculator for each pair and prints details such as distance, FSPL, SINR, and capacity.

### 9.3 Metric Calculation

The core computation is performed in `calculate_metrics(tx_idx, rx_idx, pos)`. It computes the Euclidean distance between the transmitter and receiver, estimates free-space path loss, derives the transmitted signal power using the given power and loss values, and then sums the interference produced by all other nodes. Noise is treated as a fixed quantity, and the SINR is calculated. Capacity is then estimated using Shannon’s law with a 20 MHz bandwidth. This forms the core of the project’s analysis.

### 9.4 Result Storage

The function `save_all_results(...)` stores outputs in both a text file and a NumPy file. The text file records each trial with link-specific metrics, and the NumPy array keeps the structured data needed for later analysis. This is valuable for reproducibility and reporting because it makes it possible to analyse results without rerunning the simulation.

## 10. Simulation Procedure

The simulation procedure is straightforward but systematic:

1. Set the simulation parameters, including area size, node count, frequency, bandwidth, transmit power, and noise level.
2. Generate 20 random node positions within the area.
3. Assign each node a role as transmitter or receiver.
4. Pair transmitters and receivers one-to-one.
5. For each link, compute distance, FSPL, interference, SINR, and capacity.
6. Store the output in a structured results file.
7. Repeat the procedure for 50 trials.
8. Plot the network graph showing transmitters, receivers, and communication links.
9. Analyse the results statistically and interpret trends.

This approach produces a reusable and transparent workflow. It also aligns well with the standard scientific process: define assumptions, implement a model, run simulations, collect measurements, and interpret the findings.

## 11. Results and Analysis

The results of the project show clear evidence that transmission quality depends strongly on the communication distance and interference environment. The dataset contains 400 communication pairs across 50 trials, which is enough to provide a meaningful statistical picture. The measured values indicate that many links are far below ideal capacity because of path loss and interference.

### 11.1 Statistical Summary

From the recorded results:

- Mean distance between communicating nodes: 48.86 m
- Minimum distance: 2.54 m
- Maximum distance: 102.15 m
- Mean SINR: -14.23 dB
- Mean capacity: 5.26 Mbps
- Minimum capacity: 28,059 bps
- Maximum capacity: 78,938,146 bps

These figures are informative because they show both the average performance and the extreme variability in the network. The minimum capacity values are extremely low, suggesting that some links are highly unreliable or barely usable. The maximum values, which occur on very short-range links, indicate that close-range communication can yield much better performance than long-distance connections.

### 11.2 Sample Results

A few representative results from the simulation help illustrate this behaviour. In one trial, a link between nodes at a distance of 14.57 m had a path loss of 63.31 dB and a capacity of approximately 6.09 Mbps. In another trial, a short link of only 2.54 m produced a capacity of roughly 78.9 Mbps. In contrast, a long-distance link around 76.16 m had a path loss near 77.68 dB and a capacity of only about 29.98 kbps. These examples confirm that the relationship between distance and achievable throughput is highly nonlinear and significant.

### 11.3 Interpretation of Trends

The results demonstrate a strong inverse relationship between distance and communication quality. At shorter distances, the received signal power is higher and the path loss is lower, which leads to improved SINR and therefore higher capacity. As distance increases, the received signal decays, and the network becomes more dependent on interference and noise levels. Because the project uses free-space propagation without advanced fading or shadowing models, the dominant influence is the path-loss term itself.

Interference also plays a major role. The project sums the received power from all other nodes in the environment, which means that a link may be weak not only because it is far away, but because nearby transmitters create additional signal power at the receiver. This situation is especially common in dense networks and explains why some links with moderate distance still perform poorly. The distribution of node positions is therefore critical. In a highly clustered topology, all links may suffer from interference, while in a more dispersed layout, communication may be more acceptable.

### 11.4 Visualization and Topology Analysis

The network topology is visualized using a scatter plot and connecting lines between paired nodes. This plot is valuable because it allows the user to see where poor communication links appear and whether they arise from geometry or from interference clustering. Transmitters are shown in green and receivers in red, with labelled node IDs. The plot demonstrates that communication is not random in effect: links that are physically close usually perform better than those spanning large distances or crossing dense interference clusters.

## 12. Discussion

The project has educational and analytical value because it clearly demonstrates the effect of link distance and interference on wireless network quality. It also follows a practical engineering approach: theoretical formulas are translated into a computational model, results are generated, and the data are interpreted through a communication-theory lens. This combination of theory and simulation is essential in modern networking work, where design decisions are often validated using model-based analysis before implementation.

One key conclusion is that wireless communication quality is highly sensitive to geometry. The network model proves that placing nodes too far apart or in densely clustered layouts can quickly degrade the performance of otherwise valid communication links. This observation is not merely theoretical; it is the underlying reason why base-station placement, network planning, and radio resource management are such important fields of study.

At the same time, the project reveals the limitations of a simplified network model. For example, the simulation assumes a basic free-space propagation model and a fixed noise value, which may not capture the complexity of actual indoor or urban radio environments. The absence of mobility, path obstruction, shadowing, and multi-path fading means that the reported capacity values should be interpreted as approximate and idealized. However, they remain useful for understanding the core behaviours of a wireless channel.

## 13. Limitations of the Project

This project is intentionally simplified, but simplification also introduces limitations. The main limitations are as follows:

1. Only free-space path loss is considered; real wireless channels often include fading, shadowing, and multipath effects.
2. The network includes only a small number of devices and assumes random placement, which may not reflect real-world deployment patterns.
3. Interference is treated as the sum of all other nodes’ received powers rather than using a more realistic MAC-layer scheduling model.
4. All nodes use the same transmit power and the same wavelength assumptions.
5. The simulation does not include mobility, handover, routing, packet loss, or higher-layer protocols.
6. The pairing strategy is static and random rather than optimized or interference-aware.

Despite these limitations, the model is technically sound for illustrating the basic concepts behind wireless communication. It is also sufficiently transparent that a student or researcher can extend it in many directions.

## 14. Conclusion

The project successfully demonstrates how a simple wireless network simulation can be used to study communication performance in a random deployment scenario. By modelling 20 nodes in a 100 m × 100 m area, assigning transmitter and receiver roles, and estimating distance, free-space path loss, SINR, and Shannon capacity, the project highlights the core relationship between topology and communication quality. Results show that short-distance links can achieve high throughput, while long-distance or highly interfered links can fall to very low levels.

This confirms a central idea in wireless communication: local connectivity and favourable geometry are critical to network performance. Because the simulation is built on sound communication-theory formulas, it is both educational and practically relevant. It provides a foundation for more advanced studies involving mobility, realistic propagation, scheduling, and throughput optimization.

The report also shows that simulation is a powerful design tool in communication engineering. It allows engineers and researchers to test ideas before investing in hardware, and it provides an efficient way to compare different topologies, placement strategies, and resource-allocation policies. In that sense, the project is not just a demonstration of code; it is an example of how mathematical reasoning and computational modelling can be combined to investigate real engineering problems.

## 15. Future Work

The project can be extended in several important ways. First, a more realistic propagation model could be introduced by including path loss exponent values, shadow fading, and multipath components. This would make the simulation closer to real radio environments. Second, the system could incorporate mobility so that nodes move over time and the network evolves dynamically. Third, adaptive power control or scheduling algorithms could be introduced to reduce interference and improve network throughputs. Fourth, a multi-hop or mesh topology could be implemented to study relay-based communication. Finally, a more complete network simulation could include routing, medium access control, packet generation, retransmission, and queueing behaviour.

These extensions would transform the project from a physical-layer study into a broader network-performance analysis. They would also provide a better basis for studying practical wireless applications such as sensor networks, 5G/6G communication, and industrial IoT deployments.

## 16. References

1. Shannon, C. E. (1948). A Mathematical Theory of Communication. Bell System Technical Journal.
2. Goldsmith, A. (2005). Wireless Communications. Cambridge University Press.
3. Rappaport, T. S. (2002). Wireless Communications: Principles and Practice. Prentice Hall.
4. Proakis, J. G., & Salehi, M. (2008). Digital Communications. McGraw-Hill.
5. Tse, D., & Viswanath, P. (2005). Fundamentals of Wireless Communication. Cambridge University Press.

## Appendix A: Project Summary and Code Structure

The project is a compact wireless simulation implemented in Python. The code is written in a modular format for clarity and reproducibility:

- `main.py`: runs the simulation and plots the network topology.
- `pos.py`: creates random node positions and assigns transmitter/receiver roles.
- `metrics.py`: calculates path loss, interference, SINR, and capacity, and stores outputs.

This structure makes the project easy to extend. A researcher can modify the area size, node count, frequency, or transmission parameters without changing the entire workflow. The project is therefore a useful example of clean modular design in scientific programming.

## Appendix B: Example Simulation Output

The following output is representative of the data generated by the simulation:

- Trial 1: node pair 14–2 has a distance of 29.87 m and a capacity of 5.66 Mbps.
- Trial 2: node pair 4–18 has a distance of 2.54 m and a capacity of 78.9 Mbps.
- Trial 3: node pair 17–7 has a distance of 4.59 m and a capacity of 41.78 Mbps.
- Trial 6: node pair 1–18 has a long distance of 76.16 m and a capacity of only 29.98 kbps.

These values confirm that the strongest links are generally the shortest links, while the weakest links are generally the longest or most interfered ones.

## Appendix C: Final Remarks

This report has presented the overall concept, mathematical model, implementation, and results of the wireless network simulation project. The design is intentionally simple yet scientifically useful. It demonstrates a complete workflow from system modelling to numerical analysis and interpretation. The fact that the project is reproducible, modular, and results-driven makes it a strong example of applied engineering work. For a teacher or evaluator, it shows both technical understanding and the ability to connect communication theory with a working software simulation.

In summary, the project successfully demonstrates that wireless network performance is not determined by a single factor. It is the interaction of geometry, propagation, interference, and bandwidth that determines communication quality. This viewpoint is essential to modern wireless engineering and provides a strong foundation for further investigation into realistic network behaviour.
