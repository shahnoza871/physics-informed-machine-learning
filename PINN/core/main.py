import torch
import numpy as np

from core.helpers import set_seed, load_config
from core.train import Trainer
from core.prediction import ( 
                          load_prediction_dict,
                          load_all_predictions,
                          load_steady_predictions,
                          read_benchmark,
                          plot_structured_mesh,
                          plot_unstructured_mesh,
                          animate_structured_mesh,
                          animate_unstructured_mesh, 
                          plot_animate_benchmark,
                          )
from core.eval import (
                    pinn_benchmark_residuals,
                    run_benchmark_diagnosis,)

if __name__ == "__main__":

        # ------------------------------ setting up the experiment ------------------------------------------

    set_seed()

    config = load_config()
    torch.set_default_dtype(getattr(torch, str(config.get("ftype")).split(".")[-1]))

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if not config.get("test_for_bugs"):
        trainer_path = "./prediction/pinn.pth" 
    else:
        trainer_path = "./prediction/pinn_test_for_bugs.pth"
        print("Testing for bugs!")

    benchmark_predict = True
    benchmark_file_name = str = f"tube_wout_s_par"

    if not config.get("test_run"):

        trainer_path = "./prediction/pinn.pth" 

    else:

        trainer_path = "./prediction/pinn_test_run.pth"
        print("Testing for bugs!")

    if config.get("steady"):

        load_steady_predictions(trainer_path)

    else:
        # ----------------------------- trainer -----------------------------------------------------------------

        checkpoints = torch.load(trainer_path, map_location=DEVICE)
        geom_params = checkpoints["geom_params"]

        trainer = Trainer(geom_params=geom_params)

        # lb = checkpoints["lb"].squeeze(0)
        # ub = checkpoints["ub"].squeeze(0)
        # print("SHAPES: ", lb.shape, ub.shape)

        trainer.model.load_state_dict(checkpoints["state_dict"])

        exp = checkpoints.get("experiment")

        benchmark_predict = True
        benchmark_file_name = str = f"tube_wout_s_par"

        if benchmark_predict:

            benchmark_all = read_benchmark(exp = exp, 
                                        filename=benchmark_file_name,
                                        tTerminal=5.0,
                                        dt=0.5)


            predictions = load_prediction_dict(trainer, DEVICE, benchmark_all)
            predictions_all = load_all_predictions(trainer, DEVICE, benchmark_all)

            plot_unstructured_mesh(predictions)
            animate_unstructured_mesh(predictions_all)
            plot_animate_benchmark()
        
            # ------------------------------- evaluation ------------------------------------------------------------

            pinn_benchmark_residuals(benchmark_data=benchmark_all, prediction_data=predictions_all, device=DEVICE)
            
            diagnosis_out = run_benchmark_diagnosis(
                benchmark_data=benchmark_all,
                prediction_data=predictions_all,
                out_dir="./diagnosis",
                prefix="benchmark",
            )

            print(f"Diagnosis artifacts saved to ./diagnosis")
            print(f"Metrics: {diagnosis_out['files']['metrics_csv']}")

        else:

            predictions = load_prediction_dict(trainer, DEVICE)
            predictions_all = load_all_predictions(trainer, DEVICE)

            plot_structured_mesh(predictions)
            animate_structured_mesh(predictions_all)

