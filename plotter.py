import multiprocessing as mp
import time
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np

class ProcessPlotter:
    def __init__(self, language):
        self.needs_redraw = False
        self.language = language

    def call_back(self):
        while self.pipe.poll(0):
            command = self.pipe.recv()
            if command is None:
                plt.close("all")
                return False

            img, text = command
            self.image_artist.set_data(img)

            h, w = img.shape[:2]
            self.axs[0].set_box_aspect(h / w)   # keep proportions
            self.axs[0].set_anchor("C")

            self.text_artist.set_text(text)
            self.needs_redraw = True

        if self.needs_redraw:
            self.fig.canvas.draw_idle()
            self.needs_redraw = False

        return True

    def __call__(self, pipe):
        self.pipe = pipe

        self.background_color = "0.8"
        self.fig, self.axs = plt.subplots(
            1, 2, sharex=True, sharey=True,
            gridspec_kw=dict(
                wspace=0.1,
                left=0.15,
                right=0.85,
                top=0.85,
                bottom=0.15,
            )
        )

        self.fig.patch.set_facecolor(self.background_color)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)

        # -------- LEFT IMAGE --------
        self.image_artist = self.axs[0].imshow(
            np.zeros((10, 10, 3)),
            animated=True,
            aspect="auto"
        )
        self.axs[0].set_axis_off()
        if self.language == "italian":
            vis_instr = "ISTRUZIONI VISUALI"
            text_instr = "ISTRUZIONI TESTUALI"
            text_enter = "Premi [Invio] per continuare"
        else:
            vis_instr = "VISUAL INSTRUCTIONS"
            text_instr = "TEXTUAL INSTRUCTIONS"
            text_enter = "Press [Enter] to continue"            


        self.axs[0].set_title(f"{vis_instr}\n", fontsize=24, fontweight="bold")

        self.invite_text = self.axs[0].text(
            0.05, -0.05,
            f"{text_enter}",
            transform=self.axs[0].transAxes,
            fontsize=24,
            fontweight="bold",
            color="black",
            va="top"
        )

        # -------- RIGHT TEXT --------
        background = np.ones((10, 10, 3)) * float(self.background_color)
        self.bg_artist = self.axs[1].imshow(background, animated=True)

        self.text_artist = self.axs[1].text(
            0.0, 0.95, "",
            transform=self.axs[1].transAxes,
            va="top",
            ha="left",
            fontsize=24,
            linespacing=1.5,
            wrap=True
        )

        # This tells the text it has a maximum width of 95% of the subplot
        # self.text_artist._get_wrap_line_width = lambda: self.axs[1].get_window_extent().width * 0.95

        self.axs[1].set_axis_off()
        self.axs[1].set_title(f"{text_instr}\n", fontsize=24, fontweight="bold")

        # -------- MAIN TIMER (KEEP REFERENCE!) --------
        self.update_timer = self.fig.canvas.new_timer(interval=20)
        self.update_timer.add_callback(self.call_back)
        self.update_timer.start()

        # -------- SHOW + MAXIMIZE --------
        self.fig.canvas.draw()
        self.maximize_window()
        plt.show()

    def maximize_window(self):
        mng = plt.get_current_fig_manager()
        try:
            mng.window.showMaximized()      # Qt
        except Exception:
            try:
                mng.resize(*mng.window.maxsize())  # Tk
            except Exception:
                pass

    def on_key_press(self, event):
        if event.key == "enter":
            self.pipe.send("ready")

            # turn text green when pressed Enter key
            self.invite_text.set_color("green")
            self.fig.canvas.draw_idle()

            if hasattr(self, "reset_timer"):
                self.reset_timer.stop()

            # start a 1-second timer to restore color
            self.reset_timer = self.fig.canvas.new_timer(interval=1000)
            self.reset_timer.add_callback(self.restore_invite_color)
            self.reset_timer.start()

    def restore_invite_color(self):
        self.invite_text.set_color("black")
        self.fig.canvas.draw_idle()



class NBPlot:
    def __init__(self, language):
        self.plot_pipe, plotter_pipe = mp.Pipe()
        self.plotter = ProcessPlotter(language)
        self.plot_process = mp.Process(
            target=self.plotter, args=(plotter_pipe,), daemon=True)
        self.plot_process.start()

    def plot(self, image_instructions=None, instructions=None, finished=False):
        send = self.plot_pipe.send
        if finished:
            send(None)
        else:
            data = image_instructions, instructions
            send(data)