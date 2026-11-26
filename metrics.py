import os
import numpy as np
import matplotlib.pyplot as plt
import random as rnd
from matplotlib.lines import Line2D

C = 3e8 
FREQ = 2.4e9 #Frequency 
BW = 20e6 #Bandwidth
P_TX_DBM = 20 #Power of the incoming signal
NOISE_DBM = -90  #Noise power in dBm
ar = 100 #rea of 100m x 100m
nd = 20  #number of nodes
#np.random.seed(42)
'''
#setting positions of nodes randomly in the area
def pos():
    #setting area
    ar = 100 #rea of 100m x 100m

    # setting nodes
    nd = 20  #number of nodes
    
    # setting positions of nodes randomly in the area they need to be stable for the whole simulation, so i will set them in a random way but they will be the same for all the tries
    #positions = np.random.rand(nd, 2) * ar #putting nodes in radom pos
    
    node_positions = []
    for i in range(nd):
        x = np.random.uniform(0, ar)
        y = np.random.uniform(0, ar)
        node_positions.append((x, y))
        print(f"Node {i+1} placed at: ({x:.2f}, {y:.2f})")
    return ar, nd, node_positions
    '''
# Free space path loss in dB
def fspl_db(distance_m, frequency_hz):
    if distance_m <= 0.1: return 0
    return 20 * np.log10(distance_m) + 20 * np.log10(frequency_hz) + 20 * np.log10(4 * np.pi / C)

# Calculate SINR, capacity, and distance for a given pair of nodes
def calculate_metrics(tx_idx, rx_idx, pos, interfering_tx_indices=None):
    #Signal
    dist_sig = np.linalg.norm(np.array(pos[tx_idx]) - np.array(pos[rx_idx])) #distance
    loss_sig = fspl_db(max(dist_sig, 0.1), FREQ) #path loss (FSPL in dB)
    p_sig_watts = 10**((P_TX_DBM - loss_sig - 30) / 10) #P = power

    #Interference
    interference_watts = 0
    if interfering_tx_indices is None:
        interfering_tx_indices = (
            i for i in range(len(pos)) if i != tx_idx and i != rx_idx
        )
    for interfering_tx_idx in interfering_tx_indices:
        if interfering_tx_idx != tx_idx:
            dist_i = np.linalg.norm(
                np.array(pos[interfering_tx_idx]) - np.array(pos[rx_idx])
            )
            loss_i = fspl_db(max(dist_i, 0.1), FREQ)
            p_int_watts = 10**((P_TX_DBM - loss_i - 30) / 10)
            interference_watts += p_int_watts

    noise_watts = 10**((NOISE_DBM - 30) / 10) #noise converts from wats to mwats
    sinr_linear = p_sig_watts / (interference_watts + noise_watts) #sinr
    capacity = BW * np.log2(1 + sinr_linear) #shannon_capacity
    
    return sinr_linear, capacity, dist_sig, loss_sig

# Random pairing: randomly pair available nodes
def r_data(node_positions): #add a specification for who talks with who and the name of the file which will save the data, also save the data in the correct format (one line)
    # Random pairing: shuffle nodes and pair sequentially
    available_nodes = list(range(len(node_positions)))
    rnd.shuffle(available_nodes)
    pairs = []
    
    for i in range(0, len(available_nodes) - 1, 2):
        pairs.append((available_nodes[i], available_nodes[i + 1]))
    
    # Calculate metrics for each pair and collect output
    output_lines = []
    all_transmitters = [tx_idx for tx_idx, _ in pairs]
    for tx_idx, rx_idx in pairs:
        sinr, capacity, dist, fspl = calculate_metrics(
            tx_idx, rx_idx, node_positions, all_transmitters
        )
        sinr_db = 10*np.log10(sinr)
        cap_mbps = capacity/1e6
        line = f"Nd {tx_idx:<4} | Nd {rx_idx:<4} | Dist: {dist:<7.2f}m | FSPL: {fspl:<7.2f}dB | SINR: {sinr_db:<8.2f}dB ({sinr:<10.2e}) | Capacity: {capacity:<12.2e} bps ({cap_mbps:<8.2f} Mbps)"
        output_lines.append(line)
        print(line)
    
    return pairs, output_lines


def _make_result_dtype():
    return np.dtype([
        ("trial_num", np.int32),
        ("t_count", np.int32),
        ("r_count", np.int32),
        ("tx_idx", np.int32),
        ("rx_idx", np.int32),
        ("distance", np.float64),
        ("fspl", np.float64),
        ("sinr_db", np.float64),
        ("capacity", np.float64),
    ])


def save_grouped_pair_results(
    trial_num,
    pairs,
    roles,
    node_positions,
    slot_size=3,
    append=True,
    txt_path="pairs.txt",
    npy_path="pairs.npy",
):
    if slot_size < 1:
        raise ValueError("slot_size must be at least 1")

    t_count = roles.count("T")
    r_count = roles.count("R")
    result_dtype = np.dtype([
        ("trial_num", np.int32),
        ("slot_num", np.int32),
        ("active_links", np.int32),
        ("t_count", np.int32),
        ("r_count", np.int32),
        ("tx_idx", np.int32),
        ("rx_idx", np.int32),
        ("distance", np.float64),
        ("interferer_distance_1", np.float64),
        ("interferer_distance_2", np.float64),
        ("fspl", np.float64),
        ("sinr_db", np.float64),
        ("capacity", np.float64),
    ])
    records = []
    text_lines = []
    grouped_pairs = list(pairs)
    rnd.shuffle(grouped_pairs)

    for slot_start in range(0, len(grouped_pairs), slot_size):
        slot_pairs = grouped_pairs[slot_start:slot_start + slot_size]
        active_transmitters = [tx_idx for tx_idx, _ in slot_pairs]
        slot_num = slot_start // slot_size + 1
        first_record_index = len(records)
        group_header_index = len(text_lines)
        text_lines.append(
            f"Group {slot_num} ({len(slot_pairs)} links transmit simultaneously)"
        )

        for tx_idx, rx_idx in slot_pairs:
            sinr, capacity, dist, fspl = calculate_metrics(
                tx_idx, rx_idx, node_positions, active_transmitters
            )
            interferer_distances = sorted(
                float(np.linalg.norm(
                    np.asarray(node_positions[interfering_tx_idx])
                    - np.asarray(node_positions[rx_idx])
                ))
                for interfering_tx_idx in active_transmitters
                if interfering_tx_idx != tx_idx
            )
            interferer_distances.extend(
                [-1.0] * (2 - len(interferer_distances))
            )
            sinr_db = 10 * np.log10(sinr)
            records.append((
                trial_num,
                slot_num,
                len(slot_pairs),
                t_count,
                r_count,
                tx_idx,
                rx_idx,
                dist,
                interferer_distances[0],
                interferer_distances[1],
                fspl,
                sinr_db,
                capacity,
            ))
            text_lines.append(
                f"  T{tx_idx} -> R{rx_idx} | "
                f"Data rate: {capacity / 1e6:.3f} Mbps ({capacity:.6e} bps) | "
                f"SINR: {sinr_db:.2f} dB | Distance: {dist:.2f} m"
            )

        group_rate = sum(record[-1] for record in records[first_record_index:])
        text_lines[group_header_index] += (
            f" | Combined data rate: {group_rate / 1e6:.3f} Mbps"
        )

    existing = np.empty(0, dtype=result_dtype)
    if append and os.path.exists(npy_path):
        existing = np.load(npy_path, allow_pickle=False)
        if existing.dtype.names != result_dtype.names:
            raise ValueError(f"Unexpected result fields in {npy_path}: {existing.dtype.names}")

    new_records = np.asarray(records, dtype=result_dtype)
    np.save(npy_path, np.concatenate((existing, new_records)))

    text_mode = "a" if append else "w"
    with open(txt_path, text_mode, encoding="utf-8") as output_file:
        if not append:
            output_file.write(
                f"Random pairs grouped in slots of up to {slot_size} simultaneous links\n"
            )
        output_file.write(f"Trial {trial_num}: T={t_count}, R={r_count}\n")
        for line in text_lines:
            output_file.write(line + "\n")
        output_file.write("-" * 100 + "\n")

    return new_records


def save_pair_schedule_plot(
    results,
    node_positions,
    output_path="pairs_schedule.png",
):
    if len(results) == 0:
        raise ValueError("Cannot plot an empty pair schedule")

    slot_numbers = sorted(set(results["slot_num"].tolist()))
    columns = min(4, len(slot_numbers))
    rows = (len(slot_numbers) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.5 * columns, 4.2 * rows),
        squeeze=False,
    )
    tx_color = "green"
    rx_color = "red"
    inactive_color = "lightgray"

    for axis, slot_num in zip(axes.flat, slot_numbers):
        slot_records = results[results["slot_num"] == slot_num]
        axis.scatter(
            [position[0] for position in node_positions],
            [position[1] for position in node_positions],
            c=inactive_color,
            s=10,
            alpha=0.45,
            zorder=1,
        )

        for link_index, record in enumerate(slot_records):
            tx_idx = int(record["tx_idx"])
            rx_idx = int(record["rx_idx"])
            tx_x, tx_y = node_positions[tx_idx]
            rx_x, rx_y = node_positions[rx_idx]
            link_color = plt.get_cmap("tab10")(link_index % 10)

            axis.plot(
                [tx_x, rx_x],
                [tx_y, rx_y],
                color=link_color,
                linewidth=2,
                zorder=2,
            )
            axis.scatter(tx_x, tx_y, c=tx_color, s=35, zorder=3)
            axis.scatter(rx_x, rx_y, c=rx_color, s=35, zorder=3)
            axis.text(
                (tx_x + rx_x) / 2,
                (tx_y + rx_y) / 2,
                f"{tx_idx}->{rx_idx}",
                fontsize=7,
                color=link_color,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
                zorder=4,
            )

        axis.set_title(f"Slot {slot_num}: {len(slot_records)} active links")
        axis.set_xlim(0, 100)
        axis.set_ylim(0, 100)
        axis.set_aspect("equal")
        axis.set_xlabel("X position (m)")
        axis.set_ylabel("Y position (m)")
        axis.grid(True, alpha=0.2)

    for axis in axes.flat[len(slot_numbers):]:
        axis.set_visible(False)

    trial_num = int(results["trial_num"][0])
    figure.suptitle(f"Trial {trial_num}: links communicating simultaneously")
    figure.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=tx_color, label="Transmitter"),
            Line2D([], [], marker="o", linestyle="none", color=rx_color, label="Receiver"),
            Line2D([], [], marker="o", linestyle="none", color=inactive_color, label="Inactive node"),
            Line2D([], [], color="black", linewidth=2, label="Active link (label: TX->RX)"),
        ],
        loc="lower center",
        ncol=4,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


# Saving all results from all tries to text and numpy files.
def save_all_results(trial_num, pairs, roles, node_positions, output_lines=None, append=True, txt_path="results.txt", npy_path="results.npy"):
    t_count = roles.count("T")
    r_count = roles.count("R")
    records = []

    all_transmitters = [tx_idx for tx_idx, _ in pairs]
    for tx_idx, rx_idx in pairs:
        sinr, capacity, dist, fspl = calculate_metrics(
            tx_idx, rx_idx, node_positions, all_transmitters
        )
        sinr_db = 10 * np.log10(sinr)
        records.append((trial_num, t_count, r_count, tx_idx, rx_idx, dist, fspl, sinr_db, capacity))

    new_dtype = _make_result_dtype()
    existing = np.empty(0, dtype=new_dtype)
    if append and os.path.exists(npy_path):
        existing = np.load(npy_path, allow_pickle=False)
        if existing.dtype.names != new_dtype.names:
            raise ValueError(f"Unexpected result fields in {npy_path}: {existing.dtype.names}")

    seen_records = {
        tuple(row[name].item() for name in new_dtype.names[1:])
        for row in existing
    }
    unique_records = []
    unique_output_lines = []
    for index, record in enumerate(records):
        record_key = record[1:]
        if record_key in seen_records:
            continue
        seen_records.add(record_key)
        unique_records.append(record)
        if output_lines is not None:
            unique_output_lines.append(output_lines[index])

    duplicates_removed = len(records) - len(unique_records)
    if duplicates_removed:
        print(f"Ignored {duplicates_removed} duplicate records in trial {trial_num}.")

    if unique_records:
        text_mode = "a" if append else "w"
        with open(txt_path, text_mode) as f:
            if not append or trial_num == 1:
                f.write("Trial | T | R | distance | fspl | sinr_db | capacity\n")
            f.write(f"Trial {trial_num}: T={t_count}, R={r_count}\n")
            for record in unique_records:
                _, _, _, tx_idx, rx_idx, dist, fspl, sinr_db, capacity = record
                f.write(f"T={tx_idx}, R={rx_idx} | distance={dist:.4f} m | fspl={fspl:.4f} dB | sinr={sinr_db:.4f} dB | capacity={capacity:.6e} bps\n")
            f.write("-" * 100 + "\n")

    new_array = np.concatenate([existing, np.array(unique_records, dtype=new_dtype)])

    np.save(npy_path, new_array)

    if output_lines is not None:
        for line in unique_output_lines:
            print(line)
