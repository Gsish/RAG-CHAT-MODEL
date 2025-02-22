import tkinter as tk
from tkinter import messagebox, filedialog
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from ttkbootstrap.scrolled import ScrolledText
from datetime import datetime
import os
import json
import requests
import config  
from backend import  ChatbotConfig,DocumentChatbot,DocumentLoader
from research import create_prompt_template,generate_long_report,generate_graph,generate_seaborn_graph,fetch_company_data,generate_pdf
import re

class ChatbotInterface:
    def __init__(self, root):
        self.root = root
        self.setup_window()
        self.setup_themes()
        self.setup_history_storage()
        self.setup_ui()
        self.bind_events()
        self.ch = None
        self.config = ChatbotConfig()
        self.chatbot = DocumentChatbot(self.config)
        self.FILE_TYPES = {
            "pdf": [("PDF files", "*.pdf")],
            "audio": [("Audio files", "*.mp3 *.wav")],
            "video": [("Video files", "*.mp4 *.avi *.mkv")]
        }
        self.AI_MODELS = {
            "Aarvya AI": {"icon": "🤖", "model": "default", "style": "danger-outline"},
            "Mistral": {"icon": "🌟", "model": "mistralai/mistral-7b-instruct", "style": "success-outline"},
            "Gemini Pro": {"icon": "💫", "model": "gemini-pro", "style": "info-outline"},
            "Llama": {"icon": "🦙", "model": "llama-2-70b", "style": "warning-outline"}
        }
        self.current_model = "Aarvya AI"
        self.setup_ai_configs()

    def setup_window(self):
        self.root.title("Aarvya AI Assistant")
        self.root.geometry("1200x800")

    def setup_themes(self):
        self.style = ttk.Style()
        self.style.theme_use('darkly')
        self.colors = {
            'bg': '#1a1a1a',
            'content_bg': '#2d2d2d',
            'text': '#ffffff',
            'text_secondary': '#a0a0a0',
            'user_msg_bg': '#1e3d59',
            'bot_msg_bg': '#2d4059',
            'input_bg': '#40414f'
        }
        self.style.configure('Sidebar.TFrame', background=self.colors['bg'])
        self.style.configure('Content.TFrame', background=self.colors['content_bg'])
        self.style.configure('Title.TLabel', font=('Segoe UI', 24, 'bold'),
                           foreground=self.colors['text'], background=self.colors['content_bg'])

    def setup_ui(self):
        self.main_frame = ttk.Frame(self.root, style='Content.TFrame')
        self.main_frame.pack(fill=BOTH, expand=YES)
        
        self.sidebar = ttk.Frame(self.main_frame, style='Sidebar.TFrame', width=300)
        self.sidebar.pack(side=LEFT, fill=Y, padx=0)
        self.sidebar.pack_propagate(False)
        
        brand_frame = ttk.Frame(self.sidebar, style='Sidebar.TFrame')
        brand_frame.pack(fill=X, pady=20, padx=15)
        ttk.Label(brand_frame, text="🤖 Aarvya AI", font=("Segoe UI", 20, "bold"),
                 foreground='#ffffff', background='#1a1a1a').pack(side=LEFT)
        
        ttk.Separator(self.sidebar, bootstyle="light").pack(fill=X, padx=15)
        
        buttons_frame = ttk.Frame(self.sidebar, style='Sidebar.TFrame')
        buttons_frame.pack(fill=X, pady=20, padx=15)
        
        button_configs = [
            ("✨ New Chat", "success-outline", self.new_chat),
            ("📜 History", "warning-outline", self.show_history),
            ("📁 File Operations", "info-outline", self.show_file_operations),
            ("🤖 More AI", "primary-outline", self.show_ai_models),
            ("💾 Save Chat", "success-outline", self.save_chat),
            ("🗑️ Clear Chat", "danger-outline", self.clear_chat),
            ("📊 Market Analysis & Reports", "warning-outline", self.show_report_window),
            ("🔍 General Research", "info-outline", self.show_research_window)  
        ]
        
        for text, style, command in button_configs:
            ttk.Button(buttons_frame, text=text, bootstyle=style, command=command,
                      width=25, padding=10).pack(pady=5, fill=X)

        content_frame = ttk.Frame(self.main_frame, style='Content.TFrame')
        content_frame.pack(side=LEFT, fill=BOTH, expand=YES, padx=20, pady=20)
        
        header_frame = ttk.Frame(content_frame, style='Content.TFrame')
        header_frame.pack(fill=X, pady=(0, 20))
        ttk.Label(header_frame, text="Chat Assistant", style='Title.TLabel').pack(side=LEFT)
        
        self.chat_display = ScrolledText(content_frame, padding=15, height=20,
                                       autohide=True, bootstyle="round")
        self.chat_display.pack(fill=BOTH, expand=YES, pady=(0, 20))
        
        input_frame = ttk.Frame(content_frame, style='Content.TFrame')
        input_frame.pack(fill=X, side=BOTTOM)
        
        self.prompt_input = ScrolledText(input_frame, height=4, padding=10,
                                       autohide=True, bootstyle="round")
        self.prompt_input.pack(side=LEFT, fill=X, expand=YES, padx=(0, 10))
        
        self.submit_btn = ttk.Button(input_frame, text="Send ➤", command=self.submit_prompt,
                                   bootstyle="primary", width=10, padding=10)
        self.submit_btn.pack(side=RIGHT)

        self.chat_display.tag_configure("timestamp", foreground=self.colors['text_secondary'],
                                      font=("Segoe UI", 9))
        self.chat_display.tag_configure("user_message", background=self.colors['user_msg_bg'],
                                      foreground=self.colors['text'], spacing1=10, spacing3=10)
        self.chat_display.tag_configure("bot_message", background=self.colors['bot_msg_bg'],
                                      foreground=self.colors['text'], spacing1=10, spacing3=10)
        self.chat_display.tag_configure("system_message", foreground='#4CAF50',
                                      font=("Segoe UI", 10, "italic"), spacing1=5, spacing3=5)

    def bind_events(self):
        self.prompt_input.bind('<Control-Return>', lambda e: self.submit_prompt())

    def submit_prompt(self):
        """
        Handle user prompt submission.
        Processes user input, displays it in chat, and generates AI response.
        Saves chat history after each interaction.
        """
        if self.ch == 1:
            prompt = self.prompt_input.get('1.0', 'end-1c').strip()
            if prompt:
                answer = (self.chatbot).query(prompt)
                timestamp = self.get_timestamp()
                self.save_history()
        
        # Add messages to chat
                self._add_message("You", prompt, "user_message")
                self._add_message("AI Assistant", f"Thank you for your message: {answer}", "bot_message")
        
        # Clear input and save
                self.prompt_input.delete('1.0', tk.END)
                self.save_history()


        prompt = self.prompt_input.get('1.0', 'end-1c').strip()
        if not prompt:
            return
        
        question = prompt
        
        if question:
            answer = (self.chatbot).query_directly_to_llm(question)
            timestamp = self.get_timestamp()
        
        # Add messages to chat
            self._add_message("You", prompt, "user_message")
            self._add_message("AI Assistant", f"Thank you for your message: {answer}", "bot_message")
        
        # Clear input and save
            self.prompt_input.delete('1.0', tk.END)
            self.save_history()

    def _add_message(self, sender, content, tag):
        timestamp = self.get_timestamp()
        self.chat_display.insert(tk.END, f"\n{timestamp} {sender}:\n", "timestamp")
        self.chat_display.insert(tk.END, f"{content}\n", tag)
        self.chat_display.see(tk.END)

    def get_timestamp(self):
        return datetime.now().strftime("[%H:%M:%S]")

    def new_chat(self):
        if messagebox.askyesno("New Chat", "Start a new chat? Current chat will be cleared."):
            self.chat_display.delete('1.0', tk.END)
            welcome_msg = "Start a new conversation! How can I help you today?\n"
            self.chat_display.insert(tk.END, welcome_msg, "bot_message")
            self.chat_display.see(tk.END)

    def save_chat(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".txt",
                                              filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if file_path:
            with open(file_path, 'w', encoding='utf-8') as file:
                file.write(self.chat_display.get('1.0', tk.END))
            messagebox.showinfo("Success", "Chat saved successfully!")

    def clear_chat(self):
        if messagebox.askyesno("Clear Chat", "Are you sure you want to clear the chat?"):
            self.chat_display.delete('1.0', tk.END)

    def open_pdf(self):
        file_path = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        self._add_message("You", f"Selected PDF: {file_path}", "user_message")
        docs = DocumentLoader.load_file(file_path, self.config)
        self.chatbot.initialize_qa_chain(docs)
        self._add_message("AI Assistant", "PDF loaded successfully!", "bot_message")
        self.ch = 1

    def open_folder(self):
        """Opens a folder and loads all supported files for processing."""
        try:
            folder_path = filedialog.askdirectory(title="Select Folder")
            if not folder_path:
                return  # User cancelled selection
                
            self._add_message("System", f"Loading files from: {folder_path}", "system_message")
            
            # Load documents using the configured supported extensions
            try:
                docs = self.chatbot.load_directory(folder_path)
                
                if not docs:
                    self._add_message("System", 
                                    "No supported files found in the selected directory.", 
                                    "system_message")
                    return
                    
                # Initialize QA chain with loaded documents
                self.chatbot.initialize_qa_chain(docs)
                
                # Get list of supported files that were found
                supported_files = [
                    f for f in os.listdir(folder_path) 
                    if any(f.endswith(ext) for ext in self.config.supported_extensions)
                ]
                
                # Success message with file count and types
                self._add_message("System", 
                                f"Successfully loaded {len(docs)} documents from {len(supported_files)} files\n" +
                                f"Supported files found: {', '.join(supported_files[:5])}" +
                                ("..." if len(supported_files) > 5 else ""),
                                "system_message")
                
                self.ch = 1  # Enable chat functionality
                
            except Exception as e:
                self._add_message("System", 
                                f"Error loading documents: {str(e)}", 
                                "system_message")
                self.ch = None
                
        except Exception as e:
            self._add_message("System", 
                             f"Folder operation failed: {str(e)}", 
                             "system_message")
            self.ch = None

    def open_audio(self):
        file_path = filedialog.askopenfilename(filetypes=self.FILE_TYPES["audio"])
        if file_path:
            self._add_message("System", f"Selected audio: {file_path}", "system_message")

    def open_video(self):
        file_path = filedialog.askopenfilename(filetypes=self.FILE_TYPES["video"])
        if file_path:
            self._add_message("System", f"Selected video: {file_path}", "system_message")

    def save_history(self):
        try:
            chat_content = self.chat_display.get('1.0', tk.END).strip()
            if not chat_content:
                return
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry = {'timestamp': timestamp, 'content': chat_content}
            self.chat_history.append(entry)
            with open(self.history_file, 'w', encoding='utf-8') as file:
                json.dump(self.chat_history, file, indent=2)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save history: {str(e)}")

    def show_history(self):
        history_dialog = tk.Toplevel(self.root)
        history_dialog.title("Chat History")
        history_dialog.geometry("1000x800")
        history_dialog.transient(self.root)
        history_dialog.grab_set()
        history_dialog.geometry("+%d+%d" % (
            self.root.winfo_rootx() + self.root.winfo_width()/2 - 300,
            self.root.winfo_rooty() + self.root.winfo_height()/2 - 200
        ))
        
        history_frame = ttk.Frame(history_dialog)
        history_frame.pack(fill=BOTH, expand=YES, padx=20, pady=20)
        history_list = ScrolledText(history_frame, height=15, padding=10,
                                  autohide=True, bootstyle="round")
        history_list.pack(fill=BOTH, expand=YES)
        
        for idx, entry in enumerate(self.chat_history):
            timestamp = entry['timestamp']
            history_list.insert(tk.END, f"=== Chat {idx+1} - {timestamp} ===\n", "timestamp")
            history_list.insert(tk.END, f"{entry['content'][:150]}...\n\n", "content")
        
        history_list.tag_configure("timestamp", foreground="#a0a0a0", font=("Segoe UI", 9, "bold"))
        history_list.tag_configure("content", font=("Segoe UI", 10))
        
        button_frame = ttk.Frame(history_dialog)
        button_frame.pack(fill=X, padx=20, pady=(0, 20))
        ttk.Button(button_frame, text="Load Selected",
                  command=lambda: self.load_history_entry(history_dialog),
                  bootstyle="success-outline", width=15).pack(side=LEFT, padx=5)
        ttk.Button(button_frame, text="Clear History",
                  command=lambda: self.clear_history(history_dialog),
                  bootstyle="danger-outline", width=15).pack(side=RIGHT, padx=5)

    def load_history_entry(self, dialog):
        select_dialog = tk.Toplevel(dialog)
        select_dialog.title("Select Chat Entry")
        select_dialog.geometry("300x200")
        select_dialog.transient(dialog)
        select_dialog.grab_set()
        
        entry_frame = ttk.Frame(select_dialog)
        entry_frame.pack(fill=BOTH, expand=YES, padx=20, pady=20)
        listbox = tk.Listbox(entry_frame, font=("Segoe UI", 10))
        listbox.pack(fill=BOTH, expand=YES)
        
        for idx, entry in enumerate(self.chat_history):
            timestamp = entry['timestamp']
            listbox.insert(tk.END, f"Chat {idx+1} - {timestamp}")
        
        btn_frame = ttk.Frame(select_dialog)
        btn_frame.pack(fill=X, padx=20, pady=(0, 10))
        ttk.Button(btn_frame, text="Load Selected",
                  command=lambda: self.load_selected_entry(listbox.curselection(), select_dialog, dialog),
                  bootstyle="success").pack(side=LEFT)
        ttk.Button(btn_frame, text="Cancel", command=select_dialog.destroy,
                  bootstyle="secondary").pack(side=RIGHT)

    def load_selected_entry(self, selection, select_dialog, history_dialog):
        if not selection:
            messagebox.showwarning("Selection", "Please select a chat entry")
            return
        idx = selection[0]
        if idx < 0 or idx >= len(self.chat_history):
            return
        if messagebox.askyesno("Load Chat", "Load selected chat? Current chat will be cleared."):
            self.chat_display.delete('1.0', tk.END)
            self.chat_display.insert(tk.END, self.chat_history[idx]['content'])
            self.chat_display.see(tk.END)
            select_dialog.destroy()
            history_dialog.destroy()

    def clear_history(self, dialog):
        if messagebox.askyesno("Clear History", "Are you sure you want to clear all chat history?"):
            self.chat_history = []
            try:
                os.remove(self.history_file)
            except Exception:
                pass
            dialog.destroy()

    def setup_history_storage(self):
        self.history_file = "chat_history.json"
        self.chat_history = []
        try:
            if os.path.exists(self.history_file):
                with open(self.history_file, 'r', encoding='utf-8') as file:
                    self.chat_history = json.load(file)
        except Exception:
            self.chat_history = []

    def show_file_operations(self):
        file_dialog = tk.Toplevel(self.root)
        file_dialog.title("File Operations")
        file_dialog.geometry("400x500")
        file_dialog.transient(self.root)
        file_dialog.grab_set()
        file_dialog.geometry("+%d+%d" % (
            self.root.winfo_rootx() + self.root.winfo_width()/2 - 200,
            self.root.winfo_rooty() + self.root.winfo_height()/2 - 250
        ))
        
        main_frame = ttk.Frame(file_dialog, style='Content.TFrame')
        main_frame.pack(fill=BOTH, expand=YES, padx=20, pady=20)
        ttk.Label(main_frame, text="File Operations", font=("Segoe UI", 16, "bold"),
                 style='Title.TLabel').pack(pady=(0, 20))
        
        operations = [
            ("📄 Open PDF", "denger-outline", self.open_pdf),
            ("📁 Open folder", "info-outline", self. open_folder),
            ("🎵 Open Audio", "warning-outline", self.open_audio),
            ("🎬 Open Video", "success-outline", self.open_video)
        ]
        
        for text, style, command in operations:
            ttk.Button(main_frame, text=text, command=lambda cmd=command: self.handle_file_operation(cmd, file_dialog),
                      bootstyle=style, width=30, padding=15).pack(pady=10, fill=X)
        
        ttk.Button(main_frame, text="Close", command=file_dialog.destroy,
                  bootstyle="secondary", width=20, padding=10).pack(pady=(20, 0))

    def handle_file_operation(self, operation, dialog):
        operation()
        dialog.destroy()

    def show_ai_models(self):
        ai_dialog = tk.Toplevel(self.root)
        ai_dialog.title("AI Models")
        ai_dialog.geometry("400x600")
        ai_dialog.transient(self.root)
        ai_dialog.grab_set()
        ai_dialog.geometry("+%d+%d" % (
            self.root.winfo_rootx() + self.root.winfo_width()/2 - 200,
            self.root.winfo_rooty() + self.root.winfo_height()/2 - 300
        ))
        
        main_frame = ttk.Frame(ai_dialog, style='Content.TFrame')
        main_frame.pack(fill=BOTH, expand=YES, padx=20, pady=20)
        ttk.Label(main_frame, text="Select AI Model", font=("Segoe UI", 16, "bold"),
                 style='Title.TLabel').pack(pady=(0, 20))
        
        online_status = "🟢 Online" if self.check_internet() else "🔴 Offline"
        ttk.Label(main_frame, text=online_status, font=("Segoe UI", 10),
                 foreground='#4CAF50' if self.check_internet() else '#f44336',
                 style='Title.TLabel').pack(pady=(0, 10))
        
        for name, details in self.AI_MODELS.items():
            status = "" if name == "Aarvya AI" else "(Requires Internet)"
            ttk.Button(main_frame, text=f"{details['icon']} {name} {status}",
                      command=lambda n=name: self.select_ai_model(n, ai_dialog),
                      bootstyle=details['style'], width=35, padding=15).pack(pady=10, fill=X)
        
        ttk.Separator(main_frame, bootstyle="light").pack(fill=X, pady=20)
        ttk.Label(main_frame, text="Note: Select AI Do you want use for chat ",
                 font=("Segoe UI", 9), foreground=self.colors['text_secondary'],
                 wraplength=300, justify="center").pack(pady=(0, 20))
        ttk.Button(main_frame, text="Close", command=ai_dialog.destroy,
                  bootstyle="secondary", width=20, padding=10).pack(pady=(0, 10))

    def select_ai_model(self, model_name, dialog):
        if model_name != "Aarvya AI" and not self.check_internet():
            messagebox.showwarning("Internet Required",
                                 f"{model_name} requires internet connection.\nPlease check your connection and try again.",
                                 parent=dialog)
            return
        self.current_model = model_name
        status = "online" if model_name != "Aarvya AI" else "offline"
        self._add_message("System", f"Switched to {model_name} model ({status} mode)", "system_message")
        dialog.destroy()

    def setup_ai_configs(self):
        self._add_message("System", "AI models initialized with basic configuration", "system_message")

    def get_ai_response(self, prompt):
        try:
            if not self.check_internet() and self.current_model != "Aarvya AI":
                raise Exception("No internet connection. Switching to Aarvya AI.")
            
            if self.current_model == "Aarvya AI":
                return self.get_aarvya_response(prompt)
            
            elif self.current_model == "Mistral":
                headers = {
                    "Authorization": f"Bearer {config.MISTRAL_API_KEY}",
                    "HTTP-Referer": "https://localhost:3000",
                    "X-Title": "Aarvya AI Assistant"
                }
                payload = {
                    "model": "mistralai/mistral-7b-instruct",
                    "messages": [{"role": "user", "content": prompt}]
                }
                response = requests.post("https://openrouter.ai/api/v1/chat/completions",
                                      headers=headers, json=payload)
                if response.status_code == 200:
                    return response.json()['choices'][0]['message']['content']
                raise Exception(f"API Error: {response.text}")
            
            elif self.current_model == "Llama":
                headers = {
                    "Authorization": f"Bearer {config.LLAMA_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://localhost:3000",  # Required by OpenRouter
                    "X-Title": "Aarvya AI Assistant"  # Optional identifier
                }
                payload = {
                    "model": "meta-llama/llama-2-70b-chat",  # Corrected model name
                    "messages": [{
                        "role": "user",
                        "content": prompt
                    }],
                    "temperature": 0.7,
                    "max_tokens": 2000,
                    "top_p": 0.95,
                    "frequency_penalty": 0,
                    "presence_penalty": 0,
                    "stream": False
                }
                
                try:
                    # Using the correct OpenRouter API endpoint
                    response = requests.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        return response.json()['choices'][0]['message']['content']
                    else:
                        try:
                            error_msg = response.json().get('error', {}).get('message', 'Unknown error')
                        except ValueError:
                            error_msg = response.text
                        raise Exception(f"API Error: {error_msg}")
                        
                except requests.exceptions.ConnectionError:
                    raise Exception("Connection failed. Please check your internet connection and API endpoint.")
                except requests.exceptions.Timeout:
                    raise Exception("Request timed out. Please try again.")
                except requests.exceptions.RequestException as e:
                    raise Exception(f"Network error: {str(e)}")
            
            elif self.current_model == "Gemini Pro":
                raise Exception("Gemini Pro not fully implemented due to missing client configuration")
            
        except Exception as e:
            self._add_message("System", f"Error: {str(e)}", "system_message")
            self.current_model = "Aarvya AI"
            return self.get_aarvya_response(prompt)

    def get_aarvya_response(self, prompt):
        prompt_lower = prompt.lower()
        answer = self.chatbot.query_directly_to_llm(prompt_lower)
        return answer
        

    def check_internet(self):
        try:
            requests.get("https://www.google.com", timeout=3)
            return True
        except requests.RequestException:
            return False

    def show_report_window(self):
        report_window = tk.Toplevel(self.root)
        report_window.title("Market Analysis & Reports")
        report_window.geometry("900x700")
        report_window.transient(self.root)
        report_window.grab_set()
        report_window.geometry("+%d+%d" % (
            self.root.winfo_rootx() + self.root.winfo_width()/2 - 450,
            self.root.winfo_rooty() + self.root.winfo_height()/2 - 350
        ))
        
        # Main container
        main_frame = ttk.Frame(report_window, style='Content.TFrame')
        main_frame.pack(fill=BOTH, expand=YES, padx=20, pady=20)
        
        # Header
        header_frame = ttk.Frame(main_frame, style='Content.TFrame')
        header_frame.pack(fill=X, pady=(0, 20))
        ttk.Label(header_frame, text="Market Analysis & Reports", 
                 font=("Segoe UI", 20, "bold"),
                 style='Title.TLabel').pack(side=LEFT)
        
        # Input section
        input_frame = ttk.LabelFrame(main_frame, text="Analysis Requirements", 
                                   style='Content.TFrame', padding=10)
        input_frame.pack(fill=X, pady=(0, 20))
        
        self.report_input = ScrolledText(
            input_frame, 
            height=8,
            padding=10,
            autohide=True, 
            bootstyle="round",
            font=("Segoe UI", 11)
        )
        self.report_input.pack(fill=X, pady=(5, 10))
        
        # Submit button centered below input
        submit_frame = ttk.Frame(input_frame, style='Content.TFrame')
        submit_frame.pack(fill=X, pady=(0, 10))
        ttk.Button(
            submit_frame,
            text="Submit Analysis Request ➤",
            command=lambda: self.generate_report(self.report_input.get('1.0', 'end-1c')),
            bootstyle="success",
            width=25,
            padding=10
        ).pack(pady=(0, 10))
        
        # Results section
        results_frame = ttk.LabelFrame(main_frame, text="Analysis Results", 
                                     style='Content.TFrame', padding=10)
        results_frame.pack(fill=BOTH, expand=YES)
        
        self.report_output = ScrolledText(
            results_frame,
            height=12,
            padding=10,
            autohide=True,
            bootstyle="round",
            font=("Segoe UI", 11)
        )
        self.report_output.pack(fill=BOTH, expand=YES, pady=(5, 10))
        
        # Bottom buttons
        button_frame = ttk.Frame(main_frame, style='Content.TFrame')
        button_frame.pack(fill=X, pady=(20, 0))
        
        buttons = [
            ("Save Report", "primary-outline", lambda: self.save_report(self.report_output.get('1.0', 'end-1c'))),
            ("Clear All", "danger-outline", self.clear_report_fields),
            ("Close", "secondary", report_window.destroy)
        ]
        
        for text, style, cmd in buttons:
            ttk.Button(
                button_frame,
                text=text,
                command=cmd,
                bootstyle=style,
                width=15,
                padding=10
            ).pack(side=RIGHT, padx=5)
    

    def report(self, prompt):
        """Generates a report based on company data or a general topic."""
        try:
            company_data = fetch_company_data(prompt)
            
            if not company_data:
                messagebox.showwarning("Warning", f"Could not fetch data for {prompt}. Generating general topic report.")
                user_topic = prompt
                ticker_symbol = None  # No ticker if general topic
            else:
                user_topic = prompt
                ticker_symbol = prompt

            # Create a clean filename
            filename = re.sub(r'[^a-zA-Z0-9_]', '', user_topic.replace(' ', '_'))[:50].lower()

            # Generate report content
            user_prompt = create_prompt_template(user_topic, ticker_symbol)
            content = generate_long_report(user_prompt, target_words=5000)

            # Generate visualizations
            graph_path = generate_graph(user_topic, content)
            seaborn_graph_path = generate_seaborn_graph(user_topic)

            # Generate PDF
            pdf_path = generate_pdf(content, filename, company_data, ticker_symbol)

            # Return all relevant information
            return {
                'content': content,
                'pdf_path': pdf_path,
                'graph_path': graph_path,
                'seaborn_graph_path': seaborn_graph_path,
                'company_data': company_data,
                'ticker_symbol': ticker_symbol
            }
            
        except Exception as e:
            raise Exception(f"Report generation failed: {str(e)}")

    def generate_report(self, prompt):
        """Handles the report generation and UI updates."""
        try:
            if not prompt.strip():
                messagebox.showwarning("Input Required", "Please enter analysis requirements.")
                return
                
            # Clear previous output
            self.report_output.delete('1.0', tk.END)
            self.report_output.insert(tk.END, "Generating report...\n\n")
            self.report_output.update()

            # Generate report
            result = self.report(prompt)

            # Display results
            self.report_output.delete('1.0', tk.END)
            
            # Display company info if available
            if result['company_data']:
                self.report_output.insert(tk.END, f"Company Analysis: {result['ticker_symbol']}\n\n")
            
            # Display main content
            self.report_output.insert(tk.END, result['content'])
            
            # Display file paths
            self.report_output.insert(tk.END, "\n\nGenerated Files:\n")
            self.report_output.insert(tk.END, f"PDF Report: {result['pdf_path']}\n")
            self.report_output.insert(tk.END, f"Market Graph: {result['graph_path']}\n")
            self.report_output.insert(tk.END, f"Analysis Graph: {result['seaborn_graph_path']}\n")
            
            # Show success message
            messagebox.showinfo("Success", f"Report generated successfully!\nPDF saved at: {result['pdf_path']}")
            
        except Exception as e:
            self.report_output.delete('1.0', tk.END)
            error_msg = f"Error generating report: {str(e)}"
            self.report_output.insert(tk.END, error_msg)
            messagebox.showerror("Error", error_msg)

    def save_report(self, content):
        if not content.strip():
            messagebox.showwarning("Empty Report", "No report content to save.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".txt",
                                              filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as file:
                    file.write(content)
                messagebox.showinfo("Success", "Report saved successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save report: {str(e)}")

    def clear_report_fields(self):
        if messagebox.askyesno("Clear Fields", "Clear all report fields?"):
            self.report_input.delete('1.0', tk.END)
            self.report_output.delete('1.0', tk.END)

    def show_research_window(self):
        research_window = tk.Toplevel(self.root)
        research_window.title("General Research")
        research_window.geometry("900x700")
        research_window.transient(self.root)
        research_window.grab_set()
        research_window.geometry("+%d+%d" % (
            self.root.winfo_rootx() + self.root.winfo_width()/2 - 450,
            self.root.winfo_rooty() + self.root.winfo_height()/2 - 350
        ))
        
        # Main container
        main_frame = ttk.Frame(research_window, style='Content.TFrame')
        main_frame.pack(fill=BOTH, expand=YES, padx=20, pady=20)
        
        # Header
        header_frame = ttk.Frame(main_frame, style='Content.TFrame')
        header_frame.pack(fill=X, pady=(0, 20))
        ttk.Label(header_frame, text="General Research", 
                 font=("Segoe UI", 20, "bold"),
                 style='Title.TLabel').pack(side=LEFT)
        
        # Input section
        input_frame = ttk.LabelFrame(main_frame, text="Research Topic", 
                                   style='Content.TFrame', padding=10)
        input_frame.pack(fill=X, pady=(0, 20))
        
        self.research_input = ScrolledText(
            input_frame, 
            height=8,
            padding=10,
            autohide=True, 
            bootstyle="round",
            font=("Segoe UI", 11)
        )
        self.research_input.pack(fill=X, pady=(5, 10))
        
        # Submit button centered below input
        submit_frame = ttk.Frame(input_frame, style='Content.TFrame')
        submit_frame.pack(fill=X, pady=(0, 10))
        ttk.Button(
            submit_frame,
            text="Submit Research Request ➤",
            command=lambda: self.generate_research(self.research_input.get('1.0', 'end-1c')),
            bootstyle="success",
            width=25,
            padding=10
        ).pack(pady=(0, 10))
        
        # Results section
        results_frame = ttk.LabelFrame(main_frame, text="Research Results", 
                                     style='Content.TFrame', padding=10)
        results_frame.pack(fill=BOTH, expand=YES)
        
        self.research_output = ScrolledText(
            results_frame,
            height=12,
            padding=10,
            autohide=True,
            bootstyle="round",
            font=("Segoe UI", 11)
        )
        self.research_output.pack(fill=BOTH, expand=YES, pady=(5, 10))
        
        # Bottom buttons
        button_frame = ttk.Frame(main_frame, style='Content.TFrame')
        button_frame.pack(fill=X, pady=(20, 0))
        
        buttons = [
            ("Save Research", "primary-outline", lambda: self.save_research(self.research_output.get('1.0', 'end-1c'))),
            ("Clear All", "danger-outline", self.clear_research_fields),
            ("Close", "secondary", research_window.destroy)
        ]
        
        for text, style, cmd in buttons:
            ttk.Button(
                button_frame,
                text=text,
                command=cmd,
                bootstyle=style,
                width=15,
                padding=10
            ).pack(side=RIGHT, padx=5)

    def generate_research(self, prompt):
        """Handles the research generation and UI updates."""
        try:
            if not prompt.strip():
                messagebox.showwarning("Input Required", "Please enter a research topic.")
                return
                
            # Clear previous output
            self.research_output.delete('1.0', tk.END)
            self.research_output.insert(tk.END, "Generating research...\n\n")
            self.research_output.update()

            # Generate research using the chatbot's query function
            research_content = self.chatbot.query_directly_to_llm(prompt)

            # Display results
            self.research_output.delete('1.0', tk.END)
            self.research_output.insert(tk.END, research_content)
            
            # Show success message
            messagebox.showinfo("Success", "Research generated successfully!")
            
        except Exception as e:
            self.research_output.delete('1.0', tk.END)
            error_msg = f"Error generating research: {str(e)}"
            self.research_output.insert(tk.END, error_msg)
            messagebox.showerror("Error", error_msg)

    def save_research(self, content):
        if not content.strip():
            messagebox.showwarning("Empty Research", "No research content to save.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".txt",
                                              filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as file:
                    file.write(content)
                messagebox.showinfo("Success", "Research saved successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save research: {str(e)}")

    def clear_research_fields(self):
        if messagebox.askyesno("Clear Fields", "Clear all research fields?"):
            self.research_input.delete('1.0', tk.END)
            self.research_output.delete('1.0', tk.END)

def main():
    root = ttk.Window(themename="darkly")
    app = ChatbotInterface(root)
    root.mainloop()

if __name__ == "__main__":
    main()